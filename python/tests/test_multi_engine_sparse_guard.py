"""Zero-dependency unit tests for the `--sparse` NoPE architecture guard and CLI wiring."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from shardiokv_vllm.sparse_guard import detect_nope_reason, enforce_sparse_nope_guard


def _find_cli() -> str:
    env = os.environ.get("SHARDIOKV_DAEMON_BIN")
    if env and os.path.isfile(env):
        return env
    repo = Path(__file__).resolve().parents[2]
    for cand in (
        repo / "target" / "release" / "shardiokv",
        repo / "target" / "debug" / "shardiokv",
    ):
        if cand.is_file():
            return str(cand)
    found = shutil.which("shardiokv")
    if found:
        return found
    raise RuntimeError("shardiokv binary not found")


class SparseNoPeGuardTests(unittest.TestCase):
    def test_standard_rope_models_are_allowed(self) -> None:
        qwen3 = SimpleNamespace(
            num_hidden_layers=28,
            rope_theta=1_000_000.0,
            rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0},
        )
        self.assertIsNone(detect_nope_reason(qwen3))

        # Explicit all-1 no_rope_layers mask takes precedence even when Transformers retains
        # the default `no_rope_layer_interval=4` (e.g. Llama4TextConfig / SmolLM3Config).
        all_rope = SimpleNamespace(
            num_hidden_layers=4,
            no_rope_layers=[1, 1, 1, 1],
            no_rope_layer_interval=4,
        )
        self.assertIsNone(detect_nope_reason(all_rope))

        # Shallow 2-layer model with default interval=4 has zero NoPE layers.
        shallow_interval = SimpleNamespace(
            num_hidden_layers=2,
            no_rope_layer_interval=4,
        )
        self.assertIsNone(detect_nope_reason(shallow_interval))

        # Sliding layer with theta=0 or mask=0 while full-attention layers use RoPE is allowed.
        swa_only_zero = SimpleNamespace(
            num_hidden_layers=2,
            layer_types=["sliding_attention", "full_attention"],
            layer_rope_theta=[0, 10000.0],
        )
        self.assertIsNone(detect_nope_reason(swa_only_zero))

        swa_only_mask = SimpleNamespace(
            num_hidden_layers=2,
            layer_types=["sliding_attention", "full_attention"],
            no_rope_layers=[0, 1],
            no_rope_layer_interval=4,
        )
        self.assertIsNone(detect_nope_reason(swa_only_mask))

        vllm_cfg = SimpleNamespace(
            model_config=SimpleNamespace(model="Qwen/Qwen3-8B", hf_text_config=qwen3, hf_config=qwen3)
        )
        enforce_sparse_nope_guard(vllm_cfg, allow_nope=False)

    def test_nope_architectures_refused_by_default_and_overridable(self) -> None:
        cases = [
            (
                "glimmer_layer_rope_theta_zero",
                SimpleNamespace(
                    text_config=SimpleNamespace(
                        num_hidden_layers=4,
                        layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                        layer_rope_theta=[10000.0, 10000.0, 10000.0, 0.0],
                    )
                ),
            ),
            (
                "transformers_v5_rope_parameters_none",
                SimpleNamespace(
                    rope_parameters={
                        "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                        "full_attention": {"rope_type": "none"},
                    }
                ),
            ),
            (
                "flat_rope_parameters_theta_zero",
                SimpleNamespace(rope_parameters={"rope_theta": 0}),
            ),
            (
                "nested_rope_parameters_partial_rotary_zero",
                SimpleNamespace(
                    rope_parameters={"full_attention": {"partial_rotary_factor": 0.0}}
                ),
            ),
            (
                "llama4_no_rope_layer_interval",
                SimpleNamespace(num_hidden_layers=16, no_rope_layer_interval=4),
            ),
            (
                "smollm3_no_rope_layers_mask",
                SimpleNamespace(num_hidden_layers=4, no_rope_layers=[1, 1, 1, 0]),
            ),
            (
                "explicit_no_rope_layer_index_list",
                SimpleNamespace(num_hidden_layers=16, no_rope_layers=[3, 7, 11]),
            ),
            (
                "explicit_use_rope_false",
                SimpleNamespace(use_rope=False),
            ),
        ]

        for name, hf_cfg in cases:
            with self.subTest(case=name):
                reason = detect_nope_reason(hf_cfg)
                self.assertIsNotNone(reason, f"expected NoPE detection for {name}")
                vllm_cfg = SimpleNamespace(
                    model_config=SimpleNamespace(
                        model=f"test/{name}",
                        hf_text_config=getattr(hf_cfg, "text_config", hf_cfg),
                        hf_config=hf_cfg,
                    )
                )
                with mock.patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("SHARDIOKV_SPARSE_ALLOW_NOPE", None)
                    with self.assertRaises(ValueError) as ctx:
                        enforce_sparse_nope_guard(vllm_cfg)
                    msg = str(ctx.exception)
                    self.assertIn("--sparse-allow-nope", msg)
                    self.assertIn("SupportsHMA", msg)

                # Malformed or unrecognized env values MUST NOT bypass the guard.
                for bad_val in ("", " ", "0", "false", "flase", "disabled", "no"):
                    with mock.patch.dict(os.environ, {"SHARDIOKV_SPARSE_ALLOW_NOPE": bad_val}):
                        with self.assertRaises(ValueError):
                            enforce_sparse_nope_guard(vllm_cfg)

                # Explicit affirmative env override allows launch for research use.
                for ok_val in ("1", "true", "YES", " on "):
                    with mock.patch.dict(os.environ, {"SHARDIOKV_SPARSE_ALLOW_NOPE": ok_val}):
                        enforce_sparse_nope_guard(vllm_cfg)

    def test_cli_sparse_allow_nope_flag_and_validation(self) -> None:
        cli = _find_cli()
        # --sparse-allow-nope without --sparse must fail closed with exit 2.
        bad = subprocess.run(
            [cli, "run", "--sparse-allow-nope", "--dry-run", "--", "vllm", "serve", "Qwen/Qwen3-8B"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(bad.returncode, 2)
        self.assertIn("--sparse-allow-nope requires --sparse", bad.stderr)

        # --attach combined with --peer-tls-* must fail closed with exit 2.
        bad_attach_tls = subprocess.run(
            [
                cli,
                "run",
                "--attach",
                "--peer-tls-ca",
                "/tmp/ca.pem",
                "--dry-run",
                "--",
                "vllm",
                "serve",
                "Qwen/Qwen3-8B",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(bad_attach_tls.returncode, 2)
        self.assertIn("--peer-tls-* cannot be used with --attach", bad_attach_tls.stderr)

        # --sparse --sparse-allow-nope exports SHARDIOKV_SPARSE_ALLOW_NOPE=1.
        good = subprocess.run(
            [
                cli,
                "run",
                "--sparse",
                "--sparse-allow-nope",
                "--dry-run",
                "--",
                "vllm",
                "serve",
                "Qwen/Qwen3-8B",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        plan = json.loads(good.stdout)
        extra_env = dict(plan["extra_env"])
        self.assertEqual(extra_env.get("SHARDIOKV_SPARSE"), "1")
        self.assertEqual(extra_env.get("SHARDIOKV_SPARSE_ALLOW_NOPE"), "1")


if __name__ == "__main__":
    unittest.main()
