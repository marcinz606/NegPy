import os
import re
import threading
from typing import Any, Mapping, Sequence
from negpy.infrastructure.gpu.device import GPUDevice

_BINDING = re.compile(r"^@group\(0\) @binding\(\d+\) (var.*?) (\w+): (.*;)$", re.MULTILINE)
_DECLARED = re.compile(r"^(?:fn|const|struct|@group\(0\) @binding\(\d+\) var.*?) (\w+)\b(?! *>)", re.MULTILINE)
_LINKS = ("input_tex", "output_tex")
_MAIN = "@compute @workgroup_size(8, 8)\nfn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
_READ = re.compile(r"textureLoad\(input_tex, \w+, 0\)")
_WRITE = re.compile(r"textureStore\(output_tex, \w+, (.*)\);\n}\s*$")


def _replace_once(pattern: re.Pattern, new: str, text: str) -> str:
    text, count = pattern.subn(new, text)
    if count != 1:
        raise ValueError(f"The shader needs exactly one {pattern.pattern}, found {count}")
    return text


def join_stages(sources: Sequence[str]) -> str:
    """One shader that runs per-pixel stages in a row, without the textures that would link them.

    The body of each source's main becomes a block of one main, and a variable takes the place of the
    texture between two of them, so a stage may only read the pixel it writes. The first source keeps
    its ``input_tex`` and the last its ``output_tex``; the other bindings are numbered in the order of
    the sources. Each name a source declares gets the source's index, except an ``override``."""
    declarations, blocks = [], []
    last = len(sources) - 1
    slot = 0
    for i, source in enumerate(sources):
        declared, body = source.split(_MAIN)
        names = [name for name in _DECLARED.findall(declared) if name not in _LINKS]
        if names:
            declared, body = (re.sub(rf"\b({'|'.join(names)})\b", rf"\1_{i}", text) for text in (declared, body))

        def bind(m: re.Match) -> str:
            nonlocal slot
            kind, name, rest = m.groups()
            if (name == "input_tex" and i > 0) or (name == "output_tex" and i < last):
                return ""
            slot += 1
            return f"@group(0) @binding({slot - 1}) {kind} {name}: {rest}"

        if i > 0:
            body = _replace_once(_READ, "carried", body).replace("textureDimensions(input_tex)", "textureDimensions(output_tex)")
        if i < last:
            body = _replace_once(_WRITE, r"carried = \1;\n}\n", body)
        declarations.append(_BINDING.sub(bind, declared))
        blocks.append("{\n" + body)
    return "\n".join([*declarations, _MAIN + "var carried: vec4<f32>;", *blocks, "}\n"])


def set_switches(code: str, switches: Mapping[str, bool]) -> str:
    """``code`` with its ``override`` booleans named in ``switches`` as constants of those values.

    Pipeline constants would do the same, but wgpu's OpenGL backend looks compiled programs up by module
    alone: of two pipelines that differ only in their constants, the second would run the first's program."""
    for name, value in switches.items():
        code = _replace_once(
            re.compile(rf"^override {name}: bool = \w+;$", re.MULTILINE), f"const {name}: bool = {str(value).lower()};", code
        )
    return code


class ShaderLoader:
    """
    On-demand WGSL shader compiler and cache.
    Reduces pipeline initialization overhead by reusing modules.
    """

    _cache: dict[tuple, Any] = {}
    # A module belongs to the device that compiled it: a new device after destroy_singleton empties the cache.
    _device: Any = None
    _lock = threading.Lock()

    @classmethod
    def load(cls, path: str) -> Any:
        return cls.load_joined((path,))

    @classmethod
    def load_joined(cls, paths: tuple[str, ...], switches: Mapping[str, bool] | None = None) -> Any:
        """The stages in the files ``paths`` as one shader, a module of its own for each set of ``switches``.
        See join_stages and set_switches."""
        key = (paths, tuple(sorted((switches or {}).items())))
        with cls._lock:
            gpu = GPUDevice.get()
            if gpu.device is not cls._device:
                cls._cache.clear()
                cls._device = gpu.device
            if key in cls._cache:
                return cls._cache[key]

            sources = []
            for path in paths:
                if not os.path.exists(path):
                    raise FileNotFoundError(f"Shader source missing: {path}")
                with open(path, "r", encoding="utf-8") as f:
                    sources.append(f.read())

            if not gpu.device:
                raise RuntimeError("Hardware device required for shader compilation")

            code = sources[0] if len(sources) == 1 else join_stages(sources)
            module = gpu.device.create_shader_module(code=set_switches(code, switches or {}))
            cls._cache[key] = module
            return module
