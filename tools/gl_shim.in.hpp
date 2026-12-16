// SkillSharpener's OpenGL stand-in for the "Try code" runner (the camera view panel).
//
// Code that uses OpenGL, GLFW, glad and glm compiles against this header instead of the real libraries:
//   - GLFW: one window that renders exactly one frame. glfwSwapBuffers saves the frame, and then
//     glfwWindowShouldClose returns true (a loop that ignores it is stopped at the next swap).
//   - glad: loading always succeeds.
//   - glm: the common parts (vec2/3/4, mat3/4, perspective, lookAt, translate, rotate, scale, ortho, inverse).
// Two back ends:
//   SS_GL_REAL (desktop, macOS): real OpenGL 4.1 core in an offscreen context. "Framebuffer 0" is an offscreen
//     framebuffer, saved to the PPM file named by $SS_FRAME.
//   otherwise (web): every call is printed as a line starting with "@gl@ ", and the browser replays the trace
//     with WebGL2 (web/app.js).
// Made by tools/make_gl_shim.py from tools/gl_shim.in.hpp (the GL enums are copied from Apple's gl3.h).
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef SS_GL_REAL
#define GL_SILENCE_DEPRECATION
#include <OpenGL/OpenGL.h>
#include <OpenGL/gl3.h>
#else
typedef unsigned int GLenum;
typedef unsigned char GLboolean;
typedef unsigned int GLbitfield;
typedef signed char GLbyte;
typedef short GLshort;
typedef int GLint;
typedef int GLsizei;
typedef unsigned char GLubyte;
typedef unsigned short GLushort;
typedef unsigned int GLuint;
typedef unsigned short GLhalf;
typedef float GLfloat;
typedef float GLclampf;
typedef double GLdouble;
typedef double GLclampd;
typedef void GLvoid;
typedef char GLchar;
typedef std::ptrdiff_t GLintptr;
typedef std::ptrdiff_t GLsizeiptr;
typedef int64_t GLint64;
typedef uint64_t GLuint64;
// @GL_ENUMS@
#endif

namespace ss {
inline int width = 640, height = 480;  // the window (glfwCreateWindow sets it)
inline int swaps = 0;
inline bool drew = false;
inline bool closing = false;
inline void begin();
inline void resize(int w, int h);
inline void frame();  // the frame is done: save it
}

#ifdef SS_GL_REAL
// ---------------------------------------------------------------- real OpenGL, offscreen (desktop)
namespace ss {
inline GLuint fbo = 0, color_rb = 0, depth_rb = 0;
inline void begin() {
    static bool started = false;
    if (started) return;
    started = true;
    CGLPixelFormatAttribute attributes[] = {
        kCGLPFAOpenGLProfile, (CGLPixelFormatAttribute)kCGLOGLPVersion_3_2_Core,
        kCGLPFAColorSize, (CGLPixelFormatAttribute)24, kCGLPFAAlphaSize, (CGLPixelFormatAttribute)8,
        kCGLPFADepthSize, (CGLPixelFormatAttribute)24, (CGLPixelFormatAttribute)0};
    CGLPixelFormatObj format;
    GLint count;
    CGLContextObj context;
    if (CGLChoosePixelFormat(attributes, &format, &count) != kCGLNoError || !format ||
        CGLCreateContext(format, nullptr, &context) != kCGLNoError) {
        std::fprintf(stderr, "camera view: couldn't create an OpenGL context\n");
        std::exit(1);
    }
    CGLSetCurrentContext(context);
    ::glGenFramebuffers(1, &fbo);
    ::glGenRenderbuffers(1, &color_rb);
    ::glGenRenderbuffers(1, &depth_rb);
    resize(width, height);
}
inline void resize(int w, int h) {
    width = w > 0 ? w : 1;
    height = h > 0 ? h : 1;
    GLint old_rb, old_fb;
    ::glGetIntegerv(GL_RENDERBUFFER_BINDING, &old_rb);
    ::glGetIntegerv(GL_FRAMEBUFFER_BINDING, &old_fb);
    ::glBindRenderbuffer(GL_RENDERBUFFER, color_rb);
    ::glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, width, height);
    ::glBindRenderbuffer(GL_RENDERBUFFER, depth_rb);
    ::glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, width, height);
    ::glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    ::glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, color_rb);
    ::glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, depth_rb);
    ::glBindRenderbuffer(GL_RENDERBUFFER, old_rb);
    ::glBindFramebuffer(GL_FRAMEBUFFER, old_fb ? old_fb : fbo);
    ::glViewport(0, 0, width, height);
}
inline void frame() {
    const char* path = std::getenv("SS_FRAME");
    if (!path) return;
    std::vector<unsigned char> pixels(static_cast<size_t>(width) * height * 3);
    GLint old_read;
    ::glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &old_read);
    ::glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
    ::glPixelStorei(GL_PACK_ALIGNMENT, 1);
    ::glReadPixels(0, 0, width, height, GL_RGB, GL_UNSIGNED_BYTE, pixels.data());
    ::glBindFramebuffer(GL_READ_FRAMEBUFFER, old_read);
    if (std::FILE* file = std::fopen(path, "wb")) {
        std::fprintf(file, "P6\n%d %d\n255\n", width, height);
        for (int row = height - 1; row >= 0; --row)  // OpenGL's rows go bottom to top
            std::fwrite(pixels.data() + static_cast<size_t>(row) * width * 3, 1, static_cast<size_t>(width) * 3, file);
        std::fclose(file);
    }
}
inline void bindFramebuffer(GLenum target, GLuint framebuffer) { ::glBindFramebuffer(target, framebuffer ? framebuffer : fbo); }
// shader and link errors are printed even if the code doesn't check for them (like the web view does)
inline void compileShader(GLuint shader) {
    ::glCompileShader(shader);
    GLint ok = 0, type = 0;
    ::glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (ok) return;
    ::glGetShaderiv(shader, GL_SHADER_TYPE, &type);
    char log[2048] = "";
    ::glGetShaderInfoLog(shader, sizeof log, nullptr, log);
    std::printf("camera view: %s shader: %s\n", type == GL_VERTEX_SHADER ? "vertex" : "fragment", log);
}
inline void linkProgram(GLuint program) {
    ::glLinkProgram(program);
    GLint ok = 0;
    ::glGetProgramiv(program, GL_LINK_STATUS, &ok);
    if (ok) return;
    char log[2048] = "";
    ::glGetProgramInfoLog(program, sizeof log, nullptr, log);
    std::printf("camera view: link: %s\n", log);
}
inline const bool started = (begin(), true);
}
// framebuffer 0 is the offscreen one; draws are noted so a program without glfwSwapBuffers still shows its frame
#define glBindFramebuffer(target, framebuffer) ss::bindFramebuffer(target, framebuffer)
#define glCompileShader(shader) ss::compileShader(shader)
#define glLinkProgram(program) ss::linkProgram(program)
#define glClear(...) (ss::drew = true, ::glClear(__VA_ARGS__))
#define glDrawArrays(...) (ss::drew = true, ::glDrawArrays(__VA_ARGS__))
#define glDrawElements(...) (ss::drew = true, ::glDrawElements(__VA_ARGS__))
#define glDrawArraysInstanced(...) (ss::drew = true, ::glDrawArraysInstanced(__VA_ARGS__))
#define glDrawElementsInstanced(...) (ss::drew = true, ::glDrawElementsInstanced(__VA_ARGS__))
#define glDrawElementsBaseVertex(...) (ss::drew = true, ::glDrawElementsBaseVertex(__VA_ARGS__))

#else
// ---------------------------------------------------------------- trace (web): print every call
namespace ss {
inline void begin() {}
inline void resize(int w, int h) {
    width = w > 0 ? w : 1;
    height = h > 0 ? h : 1;
    std::printf("@gl@ Window %d %d\n", width, height);
}
inline void frame() { std::printf("@gl@ Swap\n"); std::fflush(stdout); }
inline unsigned next_id = 1;
inline int unpack_alignment = 4;

inline void put(long long v) { std::printf(" %lld", v); }
inline void put(int v) { std::printf(" %d", v); }
inline void put(unsigned v) { std::printf(" %u", v); }
inline void put(unsigned char v) { std::printf(" %u", v); }
inline void put(double v) { std::printf(" %.9g", v); }
inline void put(float v) { std::printf(" %.9g", v); }
inline void put(long v) { std::printf(" %ld", v); }
inline void put(const char* text) {  // a string, as base64 (shader source, names)
    static const char* digits = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::printf(" s:");
    size_t n = std::strlen(text);
    const unsigned char* p = reinterpret_cast<const unsigned char*>(text);
    for (size_t i = 0; i < n; i += 3) {
        unsigned v = p[i] << 16 | (i + 1 < n ? p[i + 1] << 8 : 0) | (i + 2 < n ? p[i + 2] : 0);
        std::putchar(digits[v >> 18 & 63]);
        std::putchar(digits[v >> 12 & 63]);
        std::putchar(i + 1 < n ? digits[v >> 6 & 63] : '=');
        std::putchar(i + 2 < n ? digits[v & 63] : '=');
    }
}
inline void blob(const void* data, size_t n) {  // bytes, as base64 ("-" for none)
    static const char* digits = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    if (!data) { std::printf(" -"); return; }
    std::printf(" b:");
    const unsigned char* p = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < n; i += 3) {
        unsigned v = p[i] << 16 | (i + 1 < n ? p[i + 1] << 8 : 0) | (i + 2 < n ? p[i + 2] : 0);
        std::putchar(digits[v >> 18 & 63]);
        std::putchar(digits[v >> 12 & 63]);
        std::putchar(i + 1 < n ? digits[v >> 6 & 63] : '=');
        std::putchar(i + 2 < n ? digits[v & 63] : '=');
    }
}
template <class... A>
inline void emit(const char* name, A... args) {
    std::printf("@gl@ %s", name);
    (put(args), ...);
    std::printf("\n");
}
inline void gen(const char* name, GLsizei n, GLuint* ids) {
    std::printf("@gl@ %s", name);
    for (GLsizei i = 0; i < n; ++i) { ids[i] = next_id++; std::printf(" %u", ids[i]); }
    std::printf("\n");
}
inline void ids(const char* name, GLsizei n, const GLuint* ids) {
    std::printf("@gl@ %s", name);
    for (GLsizei i = 0; i < n; ++i) std::printf(" %u", ids[i]);
    std::printf("\n");
}
inline size_t pixel_bytes(GLenum format, GLenum type) {
    switch (type) {
        case GL_UNSIGNED_INT_24_8: case GL_UNSIGNED_INT_2_10_10_10_REV: case GL_UNSIGNED_INT_10F_11F_11F_REV:
        case GL_UNSIGNED_INT_5_9_9_9_REV: case GL_FLOAT_32_UNSIGNED_INT_24_8_REV:
            return type == GL_FLOAT_32_UNSIGNED_INT_24_8_REV ? 8 : 4;
        case GL_UNSIGNED_SHORT_5_6_5: case GL_UNSIGNED_SHORT_4_4_4_4: case GL_UNSIGNED_SHORT_5_5_5_1: return 2;
    }
    size_t parts = 4;
    switch (format) {
        case GL_RED: case GL_RED_INTEGER: case GL_DEPTH_COMPONENT: case GL_STENCIL_INDEX: case GL_DEPTH_STENCIL: parts = 1; break;
        case GL_RG: case GL_RG_INTEGER: parts = 2; break;
        case GL_RGB: case GL_BGR: case GL_RGB_INTEGER: parts = 3; break;
    }
    size_t each = 1;
    switch (type) {
        case GL_SHORT: case GL_UNSIGNED_SHORT: case GL_HALF_FLOAT: each = 2; break;
        case GL_INT: case GL_UNSIGNED_INT: case GL_FLOAT: each = 4; break;
    }
    return parts * each;
}
inline size_t image_bytes(GLsizei w, GLsizei h, GLsizei d, GLenum format, GLenum type) {
    if (w <= 0 || h <= 0 || d <= 0) return 0;
    size_t row = static_cast<size_t>(w) * pixel_bytes(format, type);
    size_t padded = (row + unpack_alignment - 1) / unpack_alignment * unpack_alignment;
    return padded * (static_cast<size_t>(h) * d - 1) + row;
}
}

// state
inline void glViewport(GLint x, GLint y, GLsizei w, GLsizei h) { ss::emit("Viewport", x, y, w, h); }
inline void glScissor(GLint x, GLint y, GLsizei w, GLsizei h) { ss::emit("Scissor", x, y, w, h); }
inline void glClearColor(GLfloat r, GLfloat g, GLfloat b, GLfloat a) { ss::emit("ClearColor", r, g, b, a); }
inline void glClearDepth(GLdouble d) { ss::emit("ClearDepth", d); }
inline void glClearStencil(GLint s) { ss::emit("ClearStencil", s); }
inline void glClear(GLbitfield mask) { ss::drew = true; ss::emit("Clear", mask); }
inline void glEnable(GLenum cap) { ss::emit("Enable", cap); }
inline void glDisable(GLenum cap) { ss::emit("Disable", cap); }
inline void glBlendFunc(GLenum s, GLenum d) { ss::emit("BlendFunc", s, d); }
inline void glBlendFuncSeparate(GLenum a, GLenum b, GLenum c, GLenum d) { ss::emit("BlendFuncSeparate", a, b, c, d); }
inline void glBlendEquation(GLenum mode) { ss::emit("BlendEquation", mode); }
inline void glBlendColor(GLfloat r, GLfloat g, GLfloat b, GLfloat a) { ss::emit("BlendColor", r, g, b, a); }
inline void glDepthFunc(GLenum f) { ss::emit("DepthFunc", f); }
inline void glDepthMask(GLboolean flag) { ss::emit("DepthMask", flag); }
inline void glDepthRange(GLdouble n, GLdouble f) { ss::emit("DepthRange", n, f); }
inline void glCullFace(GLenum mode) { ss::emit("CullFace", mode); }
inline void glFrontFace(GLenum mode) { ss::emit("FrontFace", mode); }
inline void glColorMask(GLboolean r, GLboolean g, GLboolean b, GLboolean a) { ss::emit("ColorMask", r, g, b, a); }
inline void glLineWidth(GLfloat w) { ss::emit("LineWidth", w); }
inline void glPointSize(GLfloat s) { ss::emit("PointSize", s); }
inline void glPolygonMode(GLenum face, GLenum mode) { ss::emit("PolygonMode", face, mode); }
inline void glPolygonOffset(GLfloat factor, GLfloat units) { ss::emit("PolygonOffset", factor, units); }
inline void glStencilFunc(GLenum f, GLint ref, GLuint mask) { ss::emit("StencilFunc", f, ref, mask); }
inline void glStencilOp(GLenum a, GLenum b, GLenum c) { ss::emit("StencilOp", a, b, c); }
inline void glStencilMask(GLuint mask) { ss::emit("StencilMask", mask); }
inline void glPixelStorei(GLenum name, GLint value) {
    if (name == GL_UNPACK_ALIGNMENT) ss::unpack_alignment = value;
    ss::emit("PixelStorei", name, value);
}
inline void glHint(GLenum, GLenum) {}
inline void glFinish() {}
inline void glFlush() {}
inline GLenum glGetError() { return GL_NO_ERROR; }
inline const GLubyte* glGetString(GLenum name) {
    return reinterpret_cast<const GLubyte*>(name == GL_VERSION ? "3.3 (WebGL2 replay)" : name == GL_SHADING_LANGUAGE_VERSION
                                            ? "3.30 (as GLSL ES 3.00)" : "SkillSharpener camera view");
}
inline void glGetIntegerv(GLenum name, GLint* out) {
    switch (name) {
        case GL_VIEWPORT: out[0] = 0; out[1] = 0; out[2] = ss::width; out[3] = ss::height; return;
        case GL_MAX_TEXTURE_SIZE: *out = 4096; return;
        case GL_MAX_VERTEX_ATTRIBS: *out = 16; return;
        case GL_MAX_TEXTURE_IMAGE_UNITS: case GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS: *out = 16; return;
        case GL_MAX_ARRAY_TEXTURE_LAYERS: *out = 256; return;
        case GL_MAJOR_VERSION: *out = 3; return;
        case GL_MINOR_VERSION: *out = 3; return;
        default: *out = 0;
    }
}
inline void glGetFloatv(GLenum name, GLfloat* out) { GLint v[4] = {}; glGetIntegerv(name, v); for (int i = 0; i < 4 && (i == 0 || name == GL_VIEWPORT); ++i) out[i] = static_cast<GLfloat>(v[i]); }
inline void glGetBooleanv(GLenum, GLboolean* out) { *out = 0; }

// buffers and vertex arrays
inline void glGenBuffers(GLsizei n, GLuint* out) { ss::gen("GenBuffers", n, out); }
inline void glDeleteBuffers(GLsizei n, const GLuint* in) { ss::ids("DeleteBuffers", n, in); }
inline void glBindBuffer(GLenum target, GLuint buffer) { ss::emit("BindBuffer", target, buffer); }
inline void glBufferData(GLenum target, GLsizeiptr size, const void* data, GLenum usage) {
    std::printf("@gl@ BufferData %u %lld", target, static_cast<long long>(size));
    ss::blob(data, static_cast<size_t>(size));
    std::printf(" %u\n", usage);
}
inline void glBufferSubData(GLenum target, GLintptr offset, GLsizeiptr size, const void* data) {
    std::printf("@gl@ BufferSubData %u %lld", target, static_cast<long long>(offset));
    ss::blob(data, static_cast<size_t>(size));
    std::printf("\n");
}
inline void glBindBufferBase(GLenum target, GLuint index, GLuint buffer) { ss::emit("BindBufferBase", target, index, buffer); }
inline void glBindBufferRange(GLenum target, GLuint index, GLuint buffer, GLintptr offset, GLsizeiptr size) {
    ss::emit("BindBufferRange", target, index, buffer, static_cast<long long>(offset), static_cast<long long>(size));
}
inline void glGenVertexArrays(GLsizei n, GLuint* out) { ss::gen("GenVertexArrays", n, out); }
inline void glDeleteVertexArrays(GLsizei n, const GLuint* in) { ss::ids("DeleteVertexArrays", n, in); }
inline void glBindVertexArray(GLuint vao) { ss::emit("BindVertexArray", vao); }
inline void glVertexAttribPointer(GLuint i, GLint size, GLenum type, GLboolean norm, GLsizei stride, const void* offset) {
    ss::emit("VertexAttribPointer", i, size, type, norm, stride, static_cast<long long>(reinterpret_cast<intptr_t>(offset)));
}
inline void glVertexAttribIPointer(GLuint i, GLint size, GLenum type, GLsizei stride, const void* offset) {
    ss::emit("VertexAttribIPointer", i, size, type, stride, static_cast<long long>(reinterpret_cast<intptr_t>(offset)));
}
inline void glEnableVertexAttribArray(GLuint i) { ss::emit("EnableVertexAttribArray", i); }
inline void glDisableVertexAttribArray(GLuint i) { ss::emit("DisableVertexAttribArray", i); }
inline void glVertexAttribDivisor(GLuint i, GLuint d) { ss::emit("VertexAttribDivisor", i, d); }
inline void glVertexAttrib1f(GLuint i, GLfloat x) { ss::emit("VertexAttrib4f", i, x, 0.0f, 0.0f, 1.0f); }
inline void glVertexAttrib2f(GLuint i, GLfloat x, GLfloat y) { ss::emit("VertexAttrib4f", i, x, y, 0.0f, 1.0f); }
inline void glVertexAttrib3f(GLuint i, GLfloat x, GLfloat y, GLfloat z) { ss::emit("VertexAttrib4f", i, x, y, z, 1.0f); }
inline void glVertexAttrib4f(GLuint i, GLfloat x, GLfloat y, GLfloat z, GLfloat w) { ss::emit("VertexAttrib4f", i, x, y, z, w); }
inline void glVertexAttrib3fv(GLuint i, const GLfloat* v) { glVertexAttrib3f(i, v[0], v[1], v[2]); }
inline void glVertexAttrib4fv(GLuint i, const GLfloat* v) { glVertexAttrib4f(i, v[0], v[1], v[2], v[3]); }

// drawing
inline void glDrawArrays(GLenum mode, GLint first, GLsizei count) { ss::drew = true; ss::emit("DrawArrays", mode, first, count); }
inline void glDrawElements(GLenum mode, GLsizei count, GLenum type, const void* offset) {
    ss::drew = true;
    ss::emit("DrawElements", mode, count, type, static_cast<long long>(reinterpret_cast<intptr_t>(offset)));
}
inline void glDrawArraysInstanced(GLenum mode, GLint first, GLsizei count, GLsizei n) {
    ss::drew = true;
    ss::emit("DrawArraysInstanced", mode, first, count, n);
}
inline void glDrawElementsInstanced(GLenum mode, GLsizei count, GLenum type, const void* offset, GLsizei n) {
    ss::drew = true;
    ss::emit("DrawElementsInstanced", mode, count, type, static_cast<long long>(reinterpret_cast<intptr_t>(offset)), n);
}

// shaders and programs
inline GLuint glCreateShader(GLenum type) { GLuint id = ss::next_id++; ss::emit("CreateShader", id, type); return id; }
inline void glShaderSource(GLuint shader, GLsizei count, const GLchar* const* strings, const GLint* lengths) {
    std::string source;
    for (GLsizei i = 0; i < count; ++i)
        source += lengths && lengths[i] >= 0 ? std::string(strings[i], lengths[i]) : std::string(strings[i]);
    std::printf("@gl@ ShaderSource %u", shader);
    ss::put(source.c_str());
    std::printf("\n");
}
inline void glCompileShader(GLuint shader) { ss::emit("CompileShader", shader); }
inline void glDeleteShader(GLuint shader) { ss::emit("DeleteShader", shader); }
inline GLuint glCreateProgram() { GLuint id = ss::next_id++; ss::emit("CreateProgram", id); return id; }
inline void glAttachShader(GLuint program, GLuint shader) { ss::emit("AttachShader", program, shader); }
inline void glDetachShader(GLuint program, GLuint shader) { ss::emit("DetachShader", program, shader); }
inline void glBindAttribLocation(GLuint program, GLuint index, const GLchar* name) { ss::emit("BindAttribLocation", program, index, name); }
inline void glLinkProgram(GLuint program) { ss::emit("LinkProgram", program); }
inline void glValidateProgram(GLuint) {}
inline void glUseProgram(GLuint program) { ss::emit("UseProgram", program); }
inline void glDeleteProgram(GLuint program) { ss::emit("DeleteProgram", program); }
inline void glGetShaderiv(GLuint, GLenum name, GLint* out) { *out = name == GL_INFO_LOG_LENGTH ? 0 : 1; }  // (errors show in the replay)
inline void glGetProgramiv(GLuint, GLenum name, GLint* out) { *out = name == GL_INFO_LOG_LENGTH ? 0 : 1; }
inline void glGetShaderInfoLog(GLuint, GLsizei size, GLsizei* length, GLchar* log) { if (length) *length = 0; if (size > 0) log[0] = 0; }
inline void glGetProgramInfoLog(GLuint, GLsizei size, GLsizei* length, GLchar* log) { if (length) *length = 0; if (size > 0) log[0] = 0; }
inline GLint glGetUniformLocation(GLuint program, const GLchar* name) {
    GLint id = static_cast<GLint>(ss::next_id++);
    ss::emit("UniformLocation", id, program, name);
    return id;
}
inline GLint glGetAttribLocation(GLuint program, const GLchar* name) {
    static GLint next = 0;
    GLint id = next++ % 16;
    ss::emit("AttribLocation", id, program, name);
    return id;
}
inline GLuint glGetUniformBlockIndex(GLuint program, const GLchar* name) {
    GLuint id = ss::next_id++;
    ss::emit("UniformBlockIndex", id, program, name);
    return id;
}
inline void glUniformBlockBinding(GLuint program, GLuint block, GLuint binding) { ss::emit("UniformBlockBinding", program, block, binding); }

// uniforms
inline void glUniform1f(GLint l, GLfloat a) { ss::emit("Uniformf", l, a); }
inline void glUniform2f(GLint l, GLfloat a, GLfloat b) { ss::emit("Uniformf", l, a, b); }
inline void glUniform3f(GLint l, GLfloat a, GLfloat b, GLfloat c) { ss::emit("Uniformf", l, a, b, c); }
inline void glUniform4f(GLint l, GLfloat a, GLfloat b, GLfloat c, GLfloat d) { ss::emit("Uniformf", l, a, b, c, d); }
inline void glUniform1i(GLint l, GLint a) { ss::emit("Uniformi", l, a); }
inline void glUniform2i(GLint l, GLint a, GLint b) { ss::emit("Uniformi", l, a, b); }
inline void glUniform3i(GLint l, GLint a, GLint b, GLint c) { ss::emit("Uniformi", l, a, b, c); }
inline void glUniform4i(GLint l, GLint a, GLint b, GLint c, GLint d) { ss::emit("Uniformi", l, a, b, c, d); }
inline void glUniform1ui(GLint l, GLuint a) { ss::emit("Uniformu", l, a); }
inline void glUniform2ui(GLint l, GLuint a, GLuint b) { ss::emit("Uniformu", l, a, b); }
inline void glUniform3ui(GLint l, GLuint a, GLuint b, GLuint c) { ss::emit("Uniformu", l, a, b, c); }
inline void glUniform4ui(GLint l, GLuint a, GLuint b, GLuint c, GLuint d) { ss::emit("Uniformu", l, a, b, c, d); }
namespace ss {
template <class T>
inline void uniform_v(GLint l, const char* kind, int size, GLsizei count, const T* v) {
    std::printf("@gl@ UniformV %d %s %d", l, kind, size);
    for (GLsizei i = 0; i < count * size; ++i) put(v[i]);
    std::printf("\n");
}
inline void matrix(GLint l, int size, GLsizei count, GLboolean transpose, const GLfloat* v) {
    std::printf("@gl@ UniformMatrix %d %d %u", l, size, transpose);
    for (GLsizei i = 0; i < count * size * size; ++i) put(v[i]);
    std::printf("\n");
}
}
inline void glUniform1fv(GLint l, GLsizei n, const GLfloat* v) { ss::uniform_v(l, "f", 1, n, v); }
inline void glUniform2fv(GLint l, GLsizei n, const GLfloat* v) { ss::uniform_v(l, "f", 2, n, v); }
inline void glUniform3fv(GLint l, GLsizei n, const GLfloat* v) { ss::uniform_v(l, "f", 3, n, v); }
inline void glUniform4fv(GLint l, GLsizei n, const GLfloat* v) { ss::uniform_v(l, "f", 4, n, v); }
inline void glUniform1iv(GLint l, GLsizei n, const GLint* v) { ss::uniform_v(l, "i", 1, n, v); }
inline void glUniform2iv(GLint l, GLsizei n, const GLint* v) { ss::uniform_v(l, "i", 2, n, v); }
inline void glUniform3iv(GLint l, GLsizei n, const GLint* v) { ss::uniform_v(l, "i", 3, n, v); }
inline void glUniform4iv(GLint l, GLsizei n, const GLint* v) { ss::uniform_v(l, "i", 4, n, v); }
inline void glUniform1uiv(GLint l, GLsizei n, const GLuint* v) { ss::uniform_v(l, "u", 1, n, v); }
inline void glUniform2uiv(GLint l, GLsizei n, const GLuint* v) { ss::uniform_v(l, "u", 2, n, v); }
inline void glUniform3uiv(GLint l, GLsizei n, const GLuint* v) { ss::uniform_v(l, "u", 3, n, v); }
inline void glUniform4uiv(GLint l, GLsizei n, const GLuint* v) { ss::uniform_v(l, "u", 4, n, v); }
inline void glUniformMatrix2fv(GLint l, GLsizei n, GLboolean t, const GLfloat* v) { ss::matrix(l, 2, n, t, v); }
inline void glUniformMatrix3fv(GLint l, GLsizei n, GLboolean t, const GLfloat* v) { ss::matrix(l, 3, n, t, v); }
inline void glUniformMatrix4fv(GLint l, GLsizei n, GLboolean t, const GLfloat* v) { ss::matrix(l, 4, n, t, v); }

// textures
inline void glGenTextures(GLsizei n, GLuint* out) { ss::gen("GenTextures", n, out); }
inline void glDeleteTextures(GLsizei n, const GLuint* in) { ss::ids("DeleteTextures", n, in); }
inline void glBindTexture(GLenum target, GLuint texture) { ss::emit("BindTexture", target, texture); }
inline void glActiveTexture(GLenum unit) { ss::emit("ActiveTexture", unit); }
inline void glTexParameteri(GLenum target, GLenum name, GLint value) { ss::emit("TexParameteri", target, name, value); }
inline void glTexParameterf(GLenum target, GLenum name, GLfloat value) { ss::emit("TexParameterf", target, name, value); }
inline void glTexParameteriv(GLenum, GLenum, const GLint*) {}
inline void glTexParameterfv(GLenum, GLenum, const GLfloat*) {}  // (border colors: WebGL has none)
inline void glTexImage2D(GLenum target, GLint level, GLint internal, GLsizei w, GLsizei h, GLint border, GLenum format,
                         GLenum type, const void* data) {
    std::printf("@gl@ TexImage2D %u %d %d %d %d %d %u %u", target, level, internal, w, h, border, format, type);
    ss::blob(data, ss::image_bytes(w, h, 1, format, type));
    std::printf("\n");
}
inline void glTexSubImage2D(GLenum target, GLint level, GLint x, GLint y, GLsizei w, GLsizei h, GLenum format, GLenum type,
                            const void* data) {
    std::printf("@gl@ TexSubImage2D %u %d %d %d %d %d %u %u", target, level, x, y, w, h, format, type);
    ss::blob(data, ss::image_bytes(w, h, 1, format, type));
    std::printf("\n");
}
inline void glTexImage3D(GLenum target, GLint level, GLint internal, GLsizei w, GLsizei h, GLsizei d, GLint border,
                         GLenum format, GLenum type, const void* data) {
    std::printf("@gl@ TexImage3D %u %d %d %d %d %d %d %u %u", target, level, internal, w, h, d, border, format, type);
    ss::blob(data, ss::image_bytes(w, h, d, format, type));
    std::printf("\n");
}
inline void glTexSubImage3D(GLenum target, GLint level, GLint x, GLint y, GLint z, GLsizei w, GLsizei h, GLsizei d,
                            GLenum format, GLenum type, const void* data) {
    std::printf("@gl@ TexSubImage3D %u %d %d %d %d %d %d %d %u %u", target, level, x, y, z, w, h, d, format, type);
    ss::blob(data, ss::image_bytes(w, h, d, format, type));
    std::printf("\n");
}
inline void glTexStorage2D(GLenum target, GLsizei levels, GLenum internal, GLsizei w, GLsizei h) { ss::emit("TexStorage2D", target, levels, internal, w, h); }
inline void glTexStorage3D(GLenum target, GLsizei levels, GLenum internal, GLsizei w, GLsizei h, GLsizei d) { ss::emit("TexStorage3D", target, levels, internal, w, h, d); }
inline void glGenerateMipmap(GLenum target) { ss::emit("GenerateMipmap", target); }

// framebuffers
inline void glGenFramebuffers(GLsizei n, GLuint* out) { ss::gen("GenFramebuffers", n, out); }
inline void glDeleteFramebuffers(GLsizei n, const GLuint* in) { ss::ids("DeleteFramebuffers", n, in); }
inline void glBindFramebuffer(GLenum target, GLuint fb) { ss::emit("BindFramebuffer", target, fb); }
inline void glFramebufferTexture2D(GLenum target, GLenum attachment, GLenum textarget, GLuint texture, GLint level) {
    ss::emit("FramebufferTexture2D", target, attachment, textarget, texture, level);
}
inline void glFramebufferTextureLayer(GLenum target, GLenum attachment, GLuint texture, GLint level, GLint layer) {
    ss::emit("FramebufferTextureLayer", target, attachment, texture, level, layer);
}
inline void glFramebufferRenderbuffer(GLenum target, GLenum attachment, GLenum rbtarget, GLuint rb) {
    ss::emit("FramebufferRenderbuffer", target, attachment, rbtarget, rb);
}
inline GLenum glCheckFramebufferStatus(GLenum) { return GL_FRAMEBUFFER_COMPLETE; }
inline void glGenRenderbuffers(GLsizei n, GLuint* out) { ss::gen("GenRenderbuffers", n, out); }
inline void glDeleteRenderbuffers(GLsizei n, const GLuint* in) { ss::ids("DeleteRenderbuffers", n, in); }
inline void glBindRenderbuffer(GLenum target, GLuint rb) { ss::emit("BindRenderbuffer", target, rb); }
inline void glRenderbufferStorage(GLenum target, GLenum format, GLsizei w, GLsizei h) { ss::emit("RenderbufferStorage", target, format, w, h); }
inline void glRenderbufferStorageMultisample(GLenum target, GLsizei samples, GLenum format, GLsizei w, GLsizei h) {
    ss::emit("RenderbufferStorageMultisample", target, samples, format, w, h);
}
inline void glBlitFramebuffer(GLint a, GLint b, GLint c, GLint d, GLint e, GLint f, GLint g, GLint h, GLbitfield mask, GLenum filter) {
    ss::emit("BlitFramebuffer", a, b, c, d, e, f, g, h, mask, filter);
}
inline void glDrawBuffers(GLsizei n, const GLenum* bufs) { ss::ids("DrawBuffers", n, bufs); }
inline void glDrawBuffer(GLenum buf) { ss::ids("DrawBuffers", 1, &buf); }
inline void glReadBuffer(GLenum buf) { ss::emit("ReadBuffer", buf); }
#endif

// ---------------------------------------------------------------- GLFW: one offscreen window, one frame
struct GLFWwindow { int width, height; void* user = nullptr; bool close = false; };
struct GLFWmonitor {};
struct GLFWvidmode { int width, height, redBits, greenBits, blueBits, refreshRate; };
struct GLFWimage { int width, height; unsigned char* pixels; };
typedef void (*GLFWglproc)();
#define GLFW_TRUE 1
#define GLFW_FALSE 0
#define GLFW_RELEASE 0
#define GLFW_PRESS 1
#define GLFW_REPEAT 2
#define GLFW_FOCUSED 0x00020001
#define GLFW_RESIZABLE 0x00020003
#define GLFW_VISIBLE 0x00020004
#define GLFW_DECORATED 0x00020005
#define GLFW_MAXIMIZED 0x00020008
#define GLFW_DEPTH_BITS 0x00021005
#define GLFW_STENCIL_BITS 0x00021006
#define GLFW_SAMPLES 0x0002100D
#define GLFW_DOUBLEBUFFER 0x00021010
#define GLFW_CONTEXT_VERSION_MAJOR 0x00022002
#define GLFW_CONTEXT_VERSION_MINOR 0x00022003
#define GLFW_OPENGL_FORWARD_COMPAT 0x00022006
#define GLFW_OPENGL_DEBUG_CONTEXT 0x00022007
#define GLFW_OPENGL_PROFILE 0x00022008
#define GLFW_SCALE_TO_MONITOR 0x0002200C
#define GLFW_COCOA_RETINA_FRAMEBUFFER 0x00023001
#define GLFW_OPENGL_CORE_PROFILE 0x00032001
#define GLFW_OPENGL_ANY_PROFILE 0
#define GLFW_CURSOR 0x00033001
#define GLFW_CURSOR_NORMAL 0x00034001
#define GLFW_CURSOR_HIDDEN 0x00034002
#define GLFW_CURSOR_DISABLED 0x00034003
#define GLFW_COCOA_CHDIR_RESOURCES 0x00051001
#define GLFW_COCOA_MENUBAR 0x00051002
#define GLFW_KEY_SPACE 32
#define GLFW_KEY_0 48
#define GLFW_KEY_1 49
#define GLFW_KEY_2 50
#define GLFW_KEY_3 51
#define GLFW_KEY_A 65
#define GLFW_KEY_D 68
#define GLFW_KEY_E 69
#define GLFW_KEY_F 70
#define GLFW_KEY_Q 81
#define GLFW_KEY_R 82
#define GLFW_KEY_S 83
#define GLFW_KEY_W 87
#define GLFW_KEY_ESCAPE 256
#define GLFW_KEY_ENTER 257
#define GLFW_KEY_TAB 258
#define GLFW_KEY_RIGHT 262
#define GLFW_KEY_LEFT 263
#define GLFW_KEY_DOWN 264
#define GLFW_KEY_UP 265
#define GLFW_KEY_LEFT_SHIFT 340
#define GLFW_KEY_LEFT_CONTROL 341
#define GLFW_KEY_LEFT_ALT 342
#define GLFW_MOUSE_BUTTON_LEFT 0
#define GLFW_MOUSE_BUTTON_RIGHT 1
#define GLFW_MOUSE_BUTTON_MIDDLE 2

inline int glfwInit() { ss::begin(); return GLFW_TRUE; }
inline void glfwTerminate() {}
inline void glfwInitHint(int, int) {}
inline void glfwWindowHint(int, int) {}
inline void glfwDefaultWindowHints() {}
inline GLFWwindow* glfwCreateWindow(int w, int h, const char*, GLFWmonitor*, GLFWwindow*) {
    static GLFWwindow window;
    window = GLFWwindow{w, h};
    ss::begin();
    ss::resize(w, h);
    return &window;
}
inline void glfwDestroyWindow(GLFWwindow*) {}
inline void glfwMakeContextCurrent(GLFWwindow*) {}
inline GLFWwindow* glfwGetCurrentContext() { return nullptr; }
inline int glfwWindowShouldClose(GLFWwindow* w) { return ss::closing || (w && w->close); }
inline void glfwSetWindowShouldClose(GLFWwindow* w, int value) { if (w) w->close = value; }
inline void glfwSwapBuffers(GLFWwindow*) {
    if (ss::swaps++ == 0) ss::frame();
    else { std::fflush(stdout); std::exit(0); }  // the loop ignored glfwWindowShouldClose: one frame is all we draw
    ss::closing = true;
    ss::drew = false;
}
inline void glfwPollEvents() {}
inline void glfwWaitEvents() {}
inline void glfwSwapInterval(int) {}
inline double glfwGetTime() { return 0.0; }
inline void glfwSetTime(double) {}
inline GLFWglproc glfwGetProcAddress(const char*) { return nullptr; }
inline void glfwGetFramebufferSize(GLFWwindow*, int* w, int* h) { if (w) *w = ss::width; if (h) *h = ss::height; }
inline void glfwGetWindowSize(GLFWwindow*, int* w, int* h) { glfwGetFramebufferSize(nullptr, w, h); }
inline void glfwSetWindowSize(GLFWwindow*, int w, int h) { ss::resize(w, h); }
inline void glfwSetWindowTitle(GLFWwindow*, const char*) {}
inline int glfwGetKey(GLFWwindow*, int) { return GLFW_RELEASE; }
inline int glfwGetMouseButton(GLFWwindow*, int) { return GLFW_RELEASE; }
inline void glfwGetCursorPos(GLFWwindow*, double* x, double* y) { if (x) *x = ss::width / 2.0; if (y) *y = ss::height / 2.0; }
inline void glfwSetCursorPos(GLFWwindow*, double, double) {}
inline void glfwSetInputMode(GLFWwindow*, int, int) {}
inline int glfwGetInputMode(GLFWwindow*, int) { return 0; }
inline void glfwSetWindowUserPointer(GLFWwindow* w, void* p) { if (w) w->user = p; }
inline void* glfwGetWindowUserPointer(GLFWwindow* w) { return w ? w->user : nullptr; }
inline GLFWmonitor* glfwGetPrimaryMonitor() { return nullptr; }
inline const GLFWvidmode* glfwGetVideoMode(GLFWmonitor*) { static GLFWvidmode mode{1920, 1080, 8, 8, 8, 60}; return &mode; }
inline void glfwGetWindowContentScale(GLFWwindow*, float* x, float* y) { if (x) *x = 1; if (y) *y = 1; }
template <class... A> inline void* glfwSetErrorCallback(A&&...) { return nullptr; }
template <class... A> inline void* glfwSetFramebufferSizeCallback(A&&...) { return nullptr; }
template <class... A> inline void* glfwSetWindowSizeCallback(A&&...) { return nullptr; }
template <class... A> inline void* glfwSetKeyCallback(A&&...) { return nullptr; }
template <class... A> inline void* glfwSetCharCallback(A&&...) { return nullptr; }
template <class... A> inline void* glfwSetCursorPosCallback(A&&...) { return nullptr; }
template <class... A> inline void* glfwSetMouseButtonCallback(A&&...) { return nullptr; }
template <class... A> inline void* glfwSetScrollCallback(A&&...) { return nullptr; }
template <class... A> inline void* glfwSetWindowFocusCallback(A&&...) { return nullptr; }
template <class... A> inline void glfwSetWindowIcon(A&&...) {}

// ---------------------------------------------------------------- glad: nothing to load
typedef void* (*GLADloadproc)(const char*);
template <class... A> inline int gladLoadGLLoader(A&&...) { return 1; }
template <class... A> inline int gladLoadGL(A&&...) { return 1; }

// at exit: a program that drew but never called glfwSwapBuffers still shows its frame
namespace ss {
struct AtExit { ~AtExit() { if (swaps == 0 && drew) frame(); } };
inline AtExit at_exit;
}

// ---------------------------------------------------------------- glm: the common parts
namespace glm {
using std::sin; using std::cos; using std::tan; using std::sqrt; using std::abs; using std::floor; using std::ceil;
using std::pow; using std::exp; using std::atan; using std::asin; using std::acos; using std::fmod;

struct vec2 {
    float x = 0, y = 0;
    vec2() = default;
    explicit vec2(float s) : x(s), y(s) {}
    vec2(float x, float y) : x(x), y(y) {}
    float& operator[](int i) { return (&x)[i]; }
    float operator[](int i) const { return (&x)[i]; }
};
struct vec4;
struct vec3 {
    float x = 0, y = 0, z = 0;
    vec3() = default;
    explicit vec3(float s) : x(s), y(s), z(s) {}
    vec3(float x, float y, float z) : x(x), y(y), z(z) {}
    vec3(vec2 v, float z) : x(v.x), y(v.y), z(z) {}
    explicit vec3(const vec4& v);
    float& operator[](int i) { return (&x)[i]; }
    float operator[](int i) const { return (&x)[i]; }
};
struct vec4 {
    float x = 0, y = 0, z = 0, w = 0;
    vec4() = default;
    explicit vec4(float s) : x(s), y(s), z(s), w(s) {}
    vec4(float x, float y, float z, float w) : x(x), y(y), z(z), w(w) {}
    vec4(vec3 v, float w) : x(v.x), y(v.y), z(v.z), w(w) {}
    float& operator[](int i) { return (&x)[i]; }
    float operator[](int i) const { return (&x)[i]; }
};
inline vec3::vec3(const vec4& v) : x(v.x), y(v.y), z(v.z) {}

#define SS_GLM_OPS(V, N)                                                                                       \
    inline V operator+(V a, const V& b) { for (int i = 0; i < N; ++i) a[i] += b[i]; return a; }               \
    inline V operator-(V a, const V& b) { for (int i = 0; i < N; ++i) a[i] -= b[i]; return a; }               \
    inline V operator*(V a, const V& b) { for (int i = 0; i < N; ++i) a[i] *= b[i]; return a; }               \
    inline V operator/(V a, const V& b) { for (int i = 0; i < N; ++i) a[i] /= b[i]; return a; }               \
    inline V operator*(V a, float s) { for (int i = 0; i < N; ++i) a[i] *= s; return a; }                     \
    inline V operator*(float s, V a) { return a * s; }                                                         \
    inline V operator/(V a, float s) { for (int i = 0; i < N; ++i) a[i] /= s; return a; }                     \
    inline V operator+(V a, float s) { for (int i = 0; i < N; ++i) a[i] += s; return a; }                     \
    inline V operator-(V a, float s) { for (int i = 0; i < N; ++i) a[i] -= s; return a; }                     \
    inline V operator-(V a) { for (int i = 0; i < N; ++i) a[i] = -a[i]; return a; }                           \
    inline V& operator+=(V& a, const V& b) { return a = a + b; }                                               \
    inline V& operator-=(V& a, const V& b) { return a = a - b; }                                               \
    inline V& operator*=(V& a, const V& b) { return a = a * b; }                                               \
    inline V& operator*=(V& a, float s) { return a = a * s; }                                                  \
    inline V& operator/=(V& a, float s) { return a = a / s; }                                                  \
    inline bool operator==(const V& a, const V& b) { for (int i = 0; i < N; ++i) if (a[i] != b[i]) return false; return true; } \
    inline float dot(const V& a, const V& b) { float s = 0; for (int i = 0; i < N; ++i) s += a[i] * b[i]; return s; } \
    inline float length(const V& a) { return std::sqrt(dot(a, a)); }                                           \
    inline float distance(const V& a, const V& b) { return length(a - b); }                                    \
    inline V normalize(const V& a) { float l = length(a); return l > 0 ? a / l : a; }                          \
    inline V mix(const V& a, const V& b, float t) { return a * (1 - t) + b * t; }                              \
    inline V min(V a, const V& b) { for (int i = 0; i < N; ++i) a[i] = a[i] < b[i] ? a[i] : b[i]; return a; } \
    inline V max(V a, const V& b) { for (int i = 0; i < N; ++i) a[i] = a[i] > b[i] ? a[i] : b[i]; return a; } \
    inline V clamp(V a, float lo, float hi) { for (int i = 0; i < N; ++i) a[i] = a[i] < lo ? lo : a[i] > hi ? hi : a[i]; return a; } \
    inline float* value_ptr(V& a) { return &a.x; }                                                             \
    inline const float* value_ptr(const V& a) { return &a.x; }
SS_GLM_OPS(vec2, 2)
SS_GLM_OPS(vec3, 3)
SS_GLM_OPS(vec4, 4)
#undef SS_GLM_OPS
inline vec3 cross(const vec3& a, const vec3& b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float mix(float a, float b, float t) { return a * (1 - t) + b * t; }
inline float clamp(float v, float lo, float hi) { return v < lo ? lo : v > hi ? hi : v; }
inline float radians(float degrees) { return degrees * 0.01745329251994329577f; }
inline float degrees(float radians) { return radians * 57.295779513082320876f; }
template <class T> constexpr T pi() { return static_cast<T>(3.14159265358979323846); }
template <class T> constexpr T two_pi() { return static_cast<T>(6.28318530717958647692); }
template <class T> constexpr T half_pi() { return static_cast<T>(1.57079632679489661923); }

struct mat4;
struct mat3 {  // column-major: c[column][row]
    vec3 c[3];
    mat3() : mat3(1.0f) {}
    explicit mat3(float s) { c[0] = {s, 0, 0}; c[1] = {0, s, 0}; c[2] = {0, 0, s}; }
    mat3(vec3 a, vec3 b, vec3 d) { c[0] = a; c[1] = b; c[2] = d; }
    explicit mat3(const mat4& m);
    vec3& operator[](int i) { return c[i]; }
    const vec3& operator[](int i) const { return c[i]; }
};
struct mat4 {
    vec4 c[4];
    mat4() : mat4(1.0f) {}  // (identity: real glm leaves it uninitialized, so write glm::mat4(1.0f))
    explicit mat4(float s) { c[0] = {s, 0, 0, 0}; c[1] = {0, s, 0, 0}; c[2] = {0, 0, s, 0}; c[3] = {0, 0, 0, s}; }
    mat4(vec4 a, vec4 b, vec4 d, vec4 e) { c[0] = a; c[1] = b; c[2] = d; c[3] = e; }
    explicit mat4(const mat3& m) : mat4(1.0f) { for (int i = 0; i < 3; ++i) c[i] = vec4(m[i], 0.0f); }
    vec4& operator[](int i) { return c[i]; }
    const vec4& operator[](int i) const { return c[i]; }
};
inline mat3::mat3(const mat4& m) { for (int i = 0; i < 3; ++i) c[i] = vec3(m[i]); }
inline vec4 operator*(const mat4& m, const vec4& v) { return m[0] * v.x + m[1] * v.y + m[2] * v.z + m[3] * v.w; }
inline vec3 operator*(const mat3& m, const vec3& v) { return m[0] * v.x + m[1] * v.y + m[2] * v.z; }
inline mat4 operator*(const mat4& a, const mat4& b) { mat4 r; for (int i = 0; i < 4; ++i) r[i] = a * b[i]; return r; }
inline mat3 operator*(const mat3& a, const mat3& b) { mat3 r; for (int i = 0; i < 3; ++i) r[i] = a * b[i]; return r; }
inline mat4& operator*=(mat4& a, const mat4& b) { return a = a * b; }
inline float* value_ptr(mat4& m) { return &m[0].x; }
inline const float* value_ptr(const mat4& m) { return &m[0].x; }
inline float* value_ptr(mat3& m) { return &m[0].x; }
inline const float* value_ptr(const mat3& m) { return &m[0].x; }
inline mat4 transpose(const mat4& m) { mat4 r; for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) r[i][j] = m[j][i]; return r; }
inline mat3 transpose(const mat3& m) { mat3 r; for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) r[i][j] = m[j][i]; return r; }
inline mat3 inverse(const mat3& m) {
    vec3 a = m[0], b = m[1], c = m[2];
    vec3 r0 = cross(b, c), r1 = cross(c, a), r2 = cross(a, b);
    float det = dot(a, r0);
    return transpose(mat3(r0 / det, r1 / det, r2 / det));
}
inline mat4 inverse(const mat4& m) {  // cofactors (like glm's)
    const float* a = value_ptr(m);
    float inv[16];
    inv[0] = a[5] * a[10] * a[15] - a[5] * a[11] * a[14] - a[9] * a[6] * a[15] + a[9] * a[7] * a[14] + a[13] * a[6] * a[11] - a[13] * a[7] * a[10];
    inv[4] = -a[4] * a[10] * a[15] + a[4] * a[11] * a[14] + a[8] * a[6] * a[15] - a[8] * a[7] * a[14] - a[12] * a[6] * a[11] + a[12] * a[7] * a[10];
    inv[8] = a[4] * a[9] * a[15] - a[4] * a[11] * a[13] - a[8] * a[5] * a[15] + a[8] * a[7] * a[13] + a[12] * a[5] * a[11] - a[12] * a[7] * a[9];
    inv[12] = -a[4] * a[9] * a[14] + a[4] * a[10] * a[13] + a[8] * a[5] * a[14] - a[8] * a[6] * a[13] - a[12] * a[5] * a[10] + a[12] * a[6] * a[9];
    inv[1] = -a[1] * a[10] * a[15] + a[1] * a[11] * a[14] + a[9] * a[2] * a[15] - a[9] * a[3] * a[14] - a[13] * a[2] * a[11] + a[13] * a[3] * a[10];
    inv[5] = a[0] * a[10] * a[15] - a[0] * a[11] * a[14] - a[8] * a[2] * a[15] + a[8] * a[3] * a[14] + a[12] * a[2] * a[11] - a[12] * a[3] * a[10];
    inv[9] = -a[0] * a[9] * a[15] + a[0] * a[11] * a[13] + a[8] * a[1] * a[15] - a[8] * a[3] * a[13] - a[12] * a[1] * a[11] + a[12] * a[3] * a[9];
    inv[13] = a[0] * a[9] * a[14] - a[0] * a[10] * a[13] - a[8] * a[1] * a[14] + a[8] * a[2] * a[13] + a[12] * a[1] * a[10] - a[12] * a[2] * a[9];
    inv[2] = a[1] * a[6] * a[15] - a[1] * a[7] * a[14] - a[5] * a[2] * a[15] + a[5] * a[3] * a[14] + a[13] * a[2] * a[7] - a[13] * a[3] * a[6];
    inv[6] = -a[0] * a[6] * a[15] + a[0] * a[7] * a[14] + a[4] * a[2] * a[15] - a[4] * a[3] * a[14] - a[12] * a[2] * a[7] + a[12] * a[3] * a[6];
    inv[10] = a[0] * a[5] * a[15] - a[0] * a[7] * a[13] - a[4] * a[1] * a[15] + a[4] * a[3] * a[13] + a[12] * a[1] * a[7] - a[12] * a[3] * a[5];
    inv[14] = -a[0] * a[5] * a[14] + a[0] * a[6] * a[13] + a[4] * a[1] * a[14] - a[4] * a[2] * a[13] - a[12] * a[1] * a[6] + a[12] * a[2] * a[5];
    inv[3] = -a[1] * a[6] * a[11] + a[1] * a[7] * a[10] + a[5] * a[2] * a[11] - a[5] * a[3] * a[10] - a[9] * a[2] * a[7] + a[9] * a[3] * a[6];
    inv[7] = a[0] * a[6] * a[11] - a[0] * a[7] * a[10] - a[4] * a[2] * a[11] + a[4] * a[3] * a[10] + a[8] * a[2] * a[7] - a[8] * a[3] * a[6];
    inv[11] = -a[0] * a[5] * a[11] + a[0] * a[7] * a[9] + a[4] * a[1] * a[11] - a[4] * a[3] * a[9] - a[8] * a[1] * a[7] + a[8] * a[3] * a[5];
    inv[15] = a[0] * a[5] * a[10] - a[0] * a[6] * a[9] - a[4] * a[1] * a[10] + a[4] * a[2] * a[9] + a[8] * a[1] * a[6] - a[8] * a[2] * a[5];
    float det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
    mat4 r;
    float* out = value_ptr(r);
    for (int i = 0; i < 16; ++i) out[i] = inv[i] / det;
    return r;
}
inline mat4 translate(const mat4& m, const vec3& v) { mat4 r = m; r[3] = m[0] * v.x + m[1] * v.y + m[2] * v.z + m[3]; return r; }
inline mat4 scale(const mat4& m, const vec3& v) { mat4 r = m; r[0] = m[0] * v.x; r[1] = m[1] * v.y; r[2] = m[2] * v.z; return r; }
inline mat4 rotate(const mat4& m, float angle, const vec3& v) {
    float c = std::cos(angle), s = std::sin(angle);
    vec3 axis = normalize(v), t = axis * (1 - c);
    mat4 rot;
    rot[0][0] = c + t.x * axis.x; rot[0][1] = t.x * axis.y + s * axis.z; rot[0][2] = t.x * axis.z - s * axis.y;
    rot[1][0] = t.y * axis.x - s * axis.z; rot[1][1] = c + t.y * axis.y; rot[1][2] = t.y * axis.z + s * axis.x;
    rot[2][0] = t.z * axis.x + s * axis.y; rot[2][1] = t.z * axis.y - s * axis.x; rot[2][2] = c + t.z * axis.z;
    mat4 r;
    r[0] = m[0] * rot[0][0] + m[1] * rot[0][1] + m[2] * rot[0][2];
    r[1] = m[0] * rot[1][0] + m[1] * rot[1][1] + m[2] * rot[1][2];
    r[2] = m[0] * rot[2][0] + m[1] * rot[2][1] + m[2] * rot[2][2];
    r[3] = m[3];
    return r;
}
inline mat4 perspective(float fovy, float aspect, float near, float far) {  // right-handed, depth -1..1
    float t = std::tan(fovy / 2);
    mat4 r(0.0f);
    r[0][0] = 1 / (aspect * t);
    r[1][1] = 1 / t;
    r[2][2] = -(far + near) / (far - near);
    r[2][3] = -1;
    r[3][2] = -(2 * far * near) / (far - near);
    return r;
}
inline mat4 ortho(float left, float right, float bottom, float top, float near = -1, float far = 1) {
    mat4 r(1.0f);
    r[0][0] = 2 / (right - left);
    r[1][1] = 2 / (top - bottom);
    r[2][2] = -2 / (far - near);
    r[3][0] = -(right + left) / (right - left);
    r[3][1] = -(top + bottom) / (top - bottom);
    r[3][2] = -(far + near) / (far - near);
    return r;
}
inline mat4 lookAt(const vec3& eye, const vec3& center, const vec3& up) {
    vec3 f = normalize(center - eye), s = normalize(cross(f, up)), u = cross(s, f);
    mat4 r(1.0f);
    r[0][0] = s.x; r[1][0] = s.y; r[2][0] = s.z;
    r[0][1] = u.x; r[1][1] = u.y; r[2][1] = u.z;
    r[0][2] = -f.x; r[1][2] = -f.y; r[2][2] = -f.z;
    r[3][0] = -dot(s, eye); r[3][1] = -dot(u, eye); r[3][2] = dot(f, eye);
    return r;
}
}  // namespace glm
