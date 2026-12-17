"""Run the finite TLC checks from an isolated temporary directory."""

import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

JAR_SHA = "936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88"


def main():
    jar = Path(sys.argv[1]).resolve()
    if hashlib.sha256(jar.read_bytes()).hexdigest() != JAR_SHA:
        raise SystemExit("expected tla2tools.jar from v1.7.4")
    with tempfile.TemporaryDirectory() as work:
        for path in Path(__file__).parent.iterdir():
            if path.suffix in {".cfg", ".tla"}:
                shutil.copy(path, work)
        subprocess.run(
            ["java", "-cp", str(jar), "pcal.trans", "-nocfg", "Witness.tla"],
            cwd=work,
            check=True,
        )
        for cfg in ("RBHonest", "RBFaulty", "Witness", "Anchored"):
            spec = "Broadcast" if cfg.startswith("RB") else cfg
            cmd = [
                "java",
                "-XX:+UseParallelGC",
                "-Xmx1024m",
                "-cp",
                str(jar),
                "tlc2.TLC",
                "-workers",
                "2",
                "-config",
                cfg + ".cfg",
                spec + ".tla",
            ]
            result = subprocess.run(
                cmd, check=False, cwd=work, capture_output=True, text=True
            )
            if result.returncode or "No error has been found" not in result.stdout:
                raise SystemExit(result.stdout + result.stderr)
            print(cfg, flush=True)
            for line in result.stdout.splitlines():
                if any(
                    s in line
                    for s in (
                        "TLC2 Version",
                        "No error",
                        "states generated,",
                        "depth of the complete",
                        "Finished in",
                    )
                ):
                    print(line, flush=True)


if __name__ == "__main__":
    main()
