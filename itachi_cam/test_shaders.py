"""Shader portability checks.

NVIDIA's GLSL compiler accepts identifiers that the spec reserves (e.g. ``half``),
while AMD and Intel drivers reject them: "'half' : reserved word". This test
fails on any machine, so such a shader never reaches users with other GPUs.
"""

import re
import unittest

try:
    from . import shaders
except ImportError:
    import shaders

# GLSL 3.30 keywords reserved for future use (spec section 3.6) plus later-version
# keywords that some drivers already reserve in 330 shaders.
RESERVED = set("""
common partition active asm class union enum typedef template this packed resource
goto inline noinline volatile public static extern external interface long short
double half fixed unsigned superp input output hvec2 hvec3 hvec4 dvec2 dvec3 dvec4
fvec2 fvec3 fvec4 sampler3DRect filter image1D image2D image3D imageCube
iimage1D iimage2D iimage3D iimageCube uimage1D uimage2D uimage3D uimageCube
image1DArray image2DArray iimage1DArray iimage2DArray uimage1DArray uimage2DArray
image1DShadow image2DShadow image1DArrayShadow image2DArrayShadow imageBuffer
iimageBuffer uimageBuffer sizeof cast namespace using row_major
sample patch subroutine precise buffer shared coherent restrict readonly writeonly
atomic_uint noperspective
""".split())

SOURCES = {name: getattr(shaders, name)
           for name in ("CROW_VS", "CROW_FS", "QUAD_VS", "ACCUM_FS", "COMPOSITE_FS")}


def identifiers(source: str) -> set[str]:
    code = re.sub(r"//[^\n]*|/\*.*?\*/", " ", source, flags=re.S)
    return set(re.findall(r"\b[A-Za-z_]\w*\b", code))


class ShaderPortabilityTests(unittest.TestCase):
    def test_no_reserved_identifiers(self):
        for name, source in SOURCES.items():
            with self.subTest(shader=name):
                self.assertEqual(identifiers(source) & RESERVED, set())

    def test_no_double_underscore_or_gl_prefixed_names(self):
        declared = r"\b(?:float|int|vec[234]|mat[234]|bool)\s+(\w+)"
        for name, source in SOURCES.items():
            for ident in re.findall(declared, source):
                with self.subTest(shader=name, ident=ident):
                    self.assertFalse(ident.startswith("gl_") or "__" in ident)

    def test_programs_compile_on_this_gpu(self):
        try:
            import moderngl
            ctx = moderngl.create_standalone_context(require=330)
        except Exception as error:  # noqa: BLE001 - no GPU in CI
            self.skipTest(f"no OpenGL 3.3 context: {error}")
        try:
            for vs, fs in (("CROW_VS", "CROW_FS"), ("QUAD_VS", "ACCUM_FS"), ("QUAD_VS", "COMPOSITE_FS")):
                with self.subTest(program=fs):
                    ctx.program(vertex_shader=SOURCES[vs], fragment_shader=SOURCES[fs]).release()
        finally:
            ctx.release()


if __name__ == "__main__":
    unittest.main()
