"""Build-time check that an image ships meteorjson and no copy of orjson.

orjson has unpatched memory-safety and key-cache vulnerabilities:
https://blog.trailofbits.com/2026/12/10/unpatched-critical-vulnerabilities-in-orjson/
The Inference packages import meteorjson, the patched fork, by name. This check
fails the build when a base image or a transitive dependency brings orjson back.

Run it with the interpreter and environment the image uses at runtime. It fails when:
- a distribution named ``orjson`` is installed,
- ``import orjson`` would resolve to anything, including the ``meteorjson[orjson]``
  import shim, which would hide an unmigrated import,
- meteorjson is missing or cannot serialise and parse.

Standalone on purpose: it uses the standard library only, so it runs in every image.
"""

import importlib.util
import re
import sys
from importlib import metadata

FORBIDDEN = "orjson"
FORBIDDEN_SHIM = "meteorjson-orjson"
REQUIRED = "meteorjson"


def _canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _requirement_name(requirement: str) -> str:
    return _canonical(re.split(r"[\s\[<>=!~;(@]", requirement.strip(), maxsplit=1)[0])


def _installed(name: str) -> list:
    return [
        distribution
        for distribution in metadata.distributions()
        if _canonical(distribution.metadata["Name"] or "") == name
    ]


def _dependents(name: str) -> list:
    dependents = set()
    for distribution in metadata.distributions():
        for requirement in distribution.requires or []:
            if _requirement_name(requirement) == name:
                dependents.add(f"{distribution.metadata['Name']} ({requirement})")
    return sorted(dependents)


def main() -> int:
    errors = []
    for name in (FORBIDDEN, FORBIDDEN_SHIM):
        for distribution in _installed(name):
            errors.append(
                f"distribution {name}=={distribution.version} is installed "
                f"at {distribution.locate_file('')}"
            )
    spec = importlib.util.find_spec(FORBIDDEN)
    if spec is not None:
        errors.append(f"`import {FORBIDDEN}` resolves to {spec.origin}")
    if errors:
        dependents = _dependents(FORBIDDEN)
        errors.append(
            "installed distributions that declare orjson: "
            + (
                ", ".join(dependents)
                if dependents
                else "none (installed directly, by a base image, or by the shim)"
            )
        )

    try:
        import meteorjson

        payload = {"key": [1, 2.5, None, "value"]}
        if meteorjson.loads(meteorjson.dumps(payload)) != payload:
            errors.append("meteorjson round trip changed the payload")
    except Exception as error:  # the build must report any load failure
        errors.append(f"{REQUIRED} is not usable: {error!r}")

    if errors:
        print("orjson check FAILED:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1
    print(f"orjson check passed: no orjson, meteorjson=={metadata.version(REQUIRED)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
