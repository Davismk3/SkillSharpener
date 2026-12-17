"""OpenGL mode (3.3 core, C++ and GLSL): find the bug, write the calls or the shader lines (checked for the key
pieces), pick the right explanation, and work out the numbers the GPU sees (strides, offsets, std140 layouts,
packed bits, atlas UVs, index counts, viewport mapping). opengl_build.py adds the build-it questions: complete
programs with blanks, vertices/uvs/indices from scratch, draw loops (run and checked), and rendering order.

Nothing here needs a GPU: the numeric questions are computed in Python, the rest are checked like C++ mode's."""
import random

import numeric
from opengl_build import fill_question, loop_question, order_question, scratch_question
from coding import bug_question, pattern_code_question, pick, short_question
from question import CORRECT, INCORRECT, RETRY, Question, ask_in_terminal
from rich import code_block

# ---------- find the bug ----------
# (code, language, why, hint): the buggy line ends with @@

BUGS = [
    ('''
glGenVertexArrays(1, &vao);
glBindVertexArray(vao);
glBindBuffer(GL_ARRAY_BUFFER, vbo);
glBufferData(GL_ARRAY_BUFFER, vertex_bytes, vertices, GL_STATIC_DRAW);
glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), (void*)0);
glEnableVertexAttribArray(0);
glBindVertexArray(0);  @@
glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
glBufferData(GL_ELEMENT_ARRAY_BUFFER, index_bytes, indices, GL_STATIC_DRAW);
''', "cpp", "The element buffer binding is part of the VAO's state, so it must be bound while the VAO is. Unbinding "
     "the VAO first leaves it with no EBO, and glDrawElements fails or draws garbage. Unbind the VAO after the EBO.",
     "Which bindings does a VAO remember?"),

    ('''
std::vector<float> vertices = buildMesh();
glBindBuffer(GL_ARRAY_BUFFER, vbo);
glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices.data(), GL_STATIC_DRAW);  @@
''', "cpp", "sizeof(vertices) is the size of the std::vector object itself (24 bytes or so), not its data. Use "
     "vertices.size() * sizeof(float).", "What does sizeof measure for a std::vector?"),

    ('''
// each vertex: x y z u v (5 floats)
glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), (void*)0);  @@
glEnableVertexAttribArray(0);
glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 5 * sizeof(float), (void*)(3 * sizeof(float)));
glEnableVertexAttribArray(1);
''', "cpp", "The stride is the distance from one vertex to the next: 5 floats for every attribute, not the "
     "attribute's own size. With 3 * sizeof(float) the positions read into the uv data.",
     "Stride: the size of what, exactly?"),

    ('''
// each vertex: x y z u v (5 floats)
glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 5 * sizeof(float), (void*)0);
glEnableVertexAttribArray(0);
glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 5 * sizeof(float), (void*)3);  @@
glEnableVertexAttribArray(1);
''', "cpp", "The offset is in bytes: the uv starts 3 floats = 12 bytes in, so (void*)(3 * sizeof(float)).",
     "What unit is the last argument in?"),

    ('''
struct Vertex { float x, y, z; GLuint data; };
// vertex shader: layout (location = 1) in uint a_data;
glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)0);
glVertexAttribPointer(1, 1, GL_UNSIGNED_INT, GL_FALSE, sizeof(Vertex), (void*)offsetof(Vertex, data));  @@
''', "cpp", "glVertexAttribPointer always hands the shader floats (the uint is converted), so a `uint` input gets "
     "garbage. Integer attributes need glVertexAttribIPointer(1, 1, GL_UNSIGNED_INT, stride, offset).",
     "Which variant keeps integers as integers?"),

    ('''
GLint light = glGetUniformLocation(program, "u_light");
glUniform1f(light, 0.8f);  @@
glUseProgram(program);
glBindVertexArray(vao);
glDrawElements(GL_TRIANGLES, count, GL_UNSIGNED_INT, 0);
''', "cpp", "glUniform* sets the uniform on the program currently in use, which isn't `program` yet. Call "
     "glUseProgram first (or use glProgramUniform1f, GL 4.1+).", "Which program does glUniform1f change?"),

    ('''
glGenTextures(1, &tex);
glBindTexture(GL_TEXTURE_2D, tex);
glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);  @@
glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
''', "cpp", "A mipmap filter with only level 0 uploaded makes the texture incomplete, and sampling it returns black. "
     "Call glGenerateMipmap(GL_TEXTURE_2D) after the upload, or use GL_LINEAR / GL_NEAREST.",
     "What does a _MIPMAP_ filter need that wasn't made?"),

    ('''
glEnable(GL_DEPTH_TEST);
while (!glfwWindowShouldClose(window)) {
    glClear(GL_COLOR_BUFFER_BIT);  @@
    drawWorld();
    glfwSwapBuffers(window);
    glfwPollEvents();
}
''', "cpp", "The depth buffer is never cleared, so last frame's depths hide this frame's geometry. "
     "glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT).", "Which buffers does the depth test read?"),

    ('''
// the mesh has triangle_count triangles; its indices are unsigned int
glBindVertexArray(vao);
glDrawElements(GL_TRIANGLES, triangle_count, GL_UNSIGNED_INT, 0);  @@
''', "cpp", "The count is the number of indices, not triangles: triangle_count * 3. As written, only a third of the "
     "mesh is drawn.", "count = how many of what?"),

    ('''
std::vector<unsigned short> indices = buildIndices();
glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.size() * sizeof(unsigned short), indices.data(), GL_STATIC_DRAW);
glDrawElements(GL_TRIANGLES, indices.size(), GL_UNSIGNED_INT, 0);  @@
''', "cpp", "The indices are 16-bit, but GL_UNSIGNED_INT reads them as 32-bit (two indices glued into one). "
     "Use GL_UNSIGNED_SHORT.", "How many bytes is each index?"),

    ('''
glm::mat4 view = camera.viewMatrix();
GLint loc = glGetUniformLocation(program, "u_view");
glUseProgram(program);
glUniformMatrix4fv(loc, 1, GL_TRUE, glm::value_ptr(view));  @@
''', "cpp", "glm stores matrices column-major, which is what OpenGL expects: transpose must be GL_FALSE. GL_TRUE "
     "flips it (the translation ends up in the bottom row).", "What order does glm store its matrices in?"),

    ('''
struct Mesh {
    GLuint vbo = 0;
    ~Mesh() { glDeleteBuffers(1, &vbo); }
};
std::vector<Mesh> meshes;
Mesh m;
glGenBuffers(1, &m.vbo);
meshes.push_back(m);  @@
''', "cpp", "push_back copies m, so two Meshes own the same buffer and both destructors delete it (m's when it "
     "goes out of scope, while meshes still uses it). Give Mesh a move constructor that zeroes the source, delete "
     "its copy constructor, and push_back(std::move(m)).", "How many objects own vbo after this line?"),

    ('''
// a 30 x 30 RGB image (3 bytes per pixel, rows packed tightly)
glBindTexture(GL_TEXTURE_2D, tex);
glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB8, 30, 30, 0, GL_RGB, GL_UNSIGNED_BYTE, pixels);  @@
''', "cpp", "Each row is 90 bytes, but OpenGL assumes rows start on 4-byte boundaries (GL_UNPACK_ALIGNMENT = 4), "
     "so every row is read 2 bytes off and the image comes out skewed. Call glPixelStorei(GL_UNPACK_ALIGNMENT, 1) "
     "first.", "What alignment does OpenGL assume for each row?"),

    ('''
glEnable(GL_BLEND);
glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
drawTransparent();  @@
drawOpaque();
''', "cpp", "Opaque geometry must be drawn first: blending mixes with what's already in the framebuffer, so glass "
     "drawn before the wall behind it blends with the clear color (and its depth then hides the wall). Draw opaque, "
     "then transparent back to front.", "What does blending mix the new color with?"),

    ('''
#version 330 core
layout (location = 0) in vec3 a_position;
layout (location = 2) in uint a_data;
out uint v_data;  @@
uniform mat4 u_mvp;
void main() {
    v_data = a_data;
    gl_Position = u_mvp * vec4(a_position, 1.0);
}
''', "glsl", "Integer outputs can't be interpolated, so the shader won't compile: it must be `flat out uint v_data;` "
     "(and `flat in` in the fragment shader).", "Can a uint be interpolated between vertices?"),

    ('''
#version 330 core
layout (location = 0) in vec3 a_position;
uniform mat4 u_model, u_view, u_projection;
void main() {
    gl_Position = u_projection * u_view * u_model * vec4(a_position, 0.0);  @@
}
''', "glsl", "A position needs w = 1.0. With w = 0 it's a direction: translation is ignored and the perspective "
     "divide by w breaks.", "What does w = 0 mean?"),

    ('''
#version 330 core
layout (location = 0) in vec3 a_position;
uniform mat4 u_model, u_view, u_projection;
void main() {
    gl_Position = u_model * u_view * u_projection * vec4(a_position, 1.0);  @@
}
''', "glsl", "With column vectors the matrix nearest the vector applies first: model, then view, then projection, "
     "so it's u_projection * u_view * u_model * v.", "Which matrix should touch the vertex first?"),

    ('''
#version 330 core
in vec2 v_uv;
uniform sampler2D u_texture;
out vec4 frag_color;
void main() {
    vec3 color = texture(u_texture, v_uv);  @@
    frag_color = vec4(color, 1.0);
}
''', "glsl", "texture() returns a vec4, and GLSL won't silently drop a component: use texture(u_texture, v_uv).rgb.",
     "What type does texture() return?"),

    ('''
// vertex shader writes: out vec2 v_uv;
#version 330 core
in vec2 uv;  @@
uniform sampler2D u_texture;
out vec4 frag_color;
void main() {
    frag_color = texture(u_texture, uv);
}
''', "glsl", "Outputs and inputs are matched by name: the vertex shader writes v_uv, so the fragment shader must "
     "read `in vec2 v_uv;` (or both use layout locations). Otherwise the program fails to link.",
     "How are vertex outputs matched to fragment inputs?"),

    ('''
#version 330 core
flat in uint v_data;  // bits 12-15: the face (0-5)
out vec4 frag_color;
uniform vec3 u_face_tints[6];
void main() {
    uint face = (v_data >> 12u) & 0xFFu;  @@
    frag_color = vec4(u_face_tints[face], 1.0);
}
''', "glsl", "The face is a 4-bit field, so the mask is 0xFu. 0xFFu also keeps bits 16-19 (whatever is packed "
     "next), giving indices past the end of u_face_tints.", "How many bits is the face field?"),
]


def bug():
    code, lang, why, hint = random.choice(BUGS)
    return bug_question(code, why, hint, lang=lang)


# ---------- write the calls (C++) and shader lines (GLSL) ----------

W = []


def write(task, requirements, model, why="", hint=None, forbid=(), glsl=False):
    W.append(lambda: pattern_code_question(task, requirements, model, why, hint, cpp=True, forbid=forbid, glsl=glsl))


ZERO = r"(0|nullptr|NULL|\( (const )?void \* \) 0|reinterpret_cast < (const )?void \* > \( 0 \))"

write("Create a vertex array object in `GLuint vao` and bind it.",
      [([r"glGenVertexArrays \( 1 , & vao \)", r"glCreateVertexArrays \( 1 , & vao \)"], "glGenVertexArrays(1, &vao)"),
       (r"glBindVertexArray \( vao \)", "glBindVertexArray(vao)")],
      "glGenVertexArrays(1, &vao);\nglBindVertexArray(vao);")
write("Make a buffer `GLuint vbo` and upload `std::vector<float> vertices` into it as the array buffer, for "
      "data you upload once and draw many times.",
      [(r"glGenBuffers \( 1 , & vbo \)", "glGenBuffers(1, &vbo)"),
       (r"glBindBuffer \( GL_ARRAY_BUFFER , vbo \)", "glBindBuffer(GL_ARRAY_BUFFER, vbo)"),
       ([r"vertices\.size \( \) \* sizeof \( (float|vertices \[ 0 \]|GLfloat) \)",
         r"sizeof \( (float|vertices \[ 0 \]|GLfloat) \) \* vertices\.size \( \)"], "the size in bytes: vertices.size() * sizeof(float)"),
       ([r"vertices\.data \( \)", r"& vertices \[ 0 \]"], "a pointer to the data: vertices.data()"),
       (r"GL_STATIC_DRAW", "the usage hint GL_STATIC_DRAW")],
      "glGenBuffers(1, &vbo);\nglBindBuffer(GL_ARRAY_BUFFER, vbo);\n"
      "glBufferData(GL_ARRAY_BUFFER, vertices.size() * sizeof(float), vertices.data(), GL_STATIC_DRAW);",
      "sizeof(vertices) would be the vector object's size, not its data's.",
      forbid=[(r"sizeof \( vertices \)", "sizeof(vertices) is the std::vector object's size, not the data's")])
write("Each vertex is 5 floats: x y z, then u v. Point attribute 0 at the position and attribute 1 at the uv, "
      "and enable both.",
      [(r"glVertexAttribPointer \( 0 , 3 , GL_FLOAT , GL_FALSE , [^,]*(5 \* sizeof \( float \)|sizeof \( float \) \* 5|20)[^,]* , " + ZERO + r" \)",
        "attribute 0: 3 floats, stride 5 floats, offset 0"),
       (r"glVertexAttribPointer \( 1 , 2 , GL_FLOAT , GL_FALSE , [^,]*(5 \* sizeof \( float \)|sizeof \( float \) \* 5|20)[^,]* , [^;]*(3 \* sizeof \( float \)|sizeof \( float \) \* 3|12)",
        "attribute 1: 2 floats, stride 5 floats, byte offset 3 * sizeof(float)"),
       (r"glEnableVertexAttribArray \( 0 \)", "glEnableVertexAttribArray(0)"),
       (r"glEnableVertexAttribArray \( 1 \)", "glEnableVertexAttribArray(1)")],
      "glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 5 * sizeof(float), (void*)0);\nglEnableVertexAttribArray(0);\n"
      "glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 5 * sizeof(float), (void*)(3 * sizeof(float)));\n"
      "glEnableVertexAttribArray(1);",
      "The stride is the whole vertex; the offset is in bytes from the start of the vertex.")
write("`struct Vertex` has a `GLuint data` member, read in the shader as `layout (location = 2) in uint a_data;`. "
      "Set up and enable attribute 2.",
      [(r"glVertexAttribIPointer \( 2 , 1 , GL_UNSIGNED_INT , sizeof \( Vertex \) , [^;]*offsetof \( Vertex , data \)",
        "glVertexAttribIPointer(2, 1, GL_UNSIGNED_INT, sizeof(Vertex), (void*)offsetof(Vertex, data))"),
       (r"glEnableVertexAttribArray \( 2 \)", "glEnableVertexAttribArray(2)")],
      "glVertexAttribIPointer(2, 1, GL_UNSIGNED_INT, sizeof(Vertex), (void*)offsetof(Vertex, data));\n"
      "glEnableVertexAttribArray(2);",
      "The I variant keeps it an integer; glVertexAttribPointer would convert it to float.",
      forbid=[(r"glVertexAttribPointer \( 2", "glVertexAttribPointer converts to float; a uint input needs the I variant")])
write("Draw `index_count` indices (`unsigned int`) from the bound VAO's element buffer, as triangles.",
      [(r"glDrawElements \( GL_TRIANGLES , index_count , GL_UNSIGNED_INT , " + ZERO + r" \)",
        "glDrawElements(GL_TRIANGLES, index_count, GL_UNSIGNED_INT, 0)")],
      "glDrawElements(GL_TRIANGLES, index_count, GL_UNSIGNED_INT, 0);",
      "The last argument is a byte offset into the bound element buffer.")
write("`program` is in use. Upload `glm::mat4 view` to its `uniform mat4 u_view`.",
      [(r"glGetUniformLocation \( program , \"u_view\" \)", "glGetUniformLocation(program, \"u_view\")"),
       (r"glUniformMatrix4fv \( [^,]+ , 1 , GL_FALSE , (glm::value_ptr \( view \)|& view \[ 0 \] \[ 0 \])",
        "glUniformMatrix4fv(loc, 1, GL_FALSE, glm::value_ptr(view))")],
      "GLint loc = glGetUniformLocation(program, \"u_view\");\nglUniformMatrix4fv(loc, 1, GL_FALSE, glm::value_ptr(view));",
      "glm is column-major like OpenGL, so no transpose.")
write("Turn on ordinary (non-premultiplied) alpha blending.",
      [(r"glEnable \( GL_BLEND \)", "glEnable(GL_BLEND)"),
       (r"glBlendFunc \( GL_SRC_ALPHA , GL_ONE_MINUS_SRC_ALPHA \)", "glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)")],
      "glEnable(GL_BLEND);\nglBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);",
      "result = src.rgb * src.a + dst.rgb * (1 - src.a).")
write("Turn on depth testing, and clear the color and depth buffers at the start of a frame.",
      [(r"glEnable \( GL_DEPTH_TEST \)", "glEnable(GL_DEPTH_TEST)"),
       ([r"glClear \( GL_COLOR_BUFFER_BIT \| GL_DEPTH_BUFFER_BIT \)", r"glClear \( GL_DEPTH_BUFFER_BIT \| GL_COLOR_BUFFER_BIT \)"],
        "glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)")],
      "glEnable(GL_DEPTH_TEST);\nglClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);")
write("Bind texture `atlas` to texture unit 3, and point `program`'s (in use) `uniform sampler2D u_atlas` at that unit.",
      [(r"glActiveTexture \( GL_TEXTURE3 \)", "glActiveTexture(GL_TEXTURE3)"),
       (r"glBindTexture \( GL_TEXTURE_2D , atlas \)", "glBindTexture(GL_TEXTURE_2D, atlas)"),
       (r"glUniform1i \( [^;]*u_atlas[^;]* , 3 \)|glUniform1i \( \w+ , 3 \)", "glUniform1i(location of u_atlas, 3)")],
      "glActiveTexture(GL_TEXTURE3);\nglBindTexture(GL_TEXTURE_2D, atlas);\n"
      "glUniform1i(glGetUniformLocation(program, \"u_atlas\"), 3);",
      "A sampler uniform holds the unit's number (3), not the enum GL_TEXTURE3.",
      forbid=[(r"glUniform1i \([^;]*GL_TEXTURE3", "the sampler gets the unit number 3, not GL_TEXTURE3")])
write("Make the bound GL_TEXTURE_2D crisp pixel art: no smoothing when it's magnified or minified (no mipmaps).",
      [(r"glTexParameteri \( GL_TEXTURE_2D , GL_TEXTURE_MIN_FILTER , GL_NEAREST \)", "GL_TEXTURE_MIN_FILTER = GL_NEAREST"),
       (r"glTexParameteri \( GL_TEXTURE_2D , GL_TEXTURE_MAG_FILTER , GL_NEAREST \)", "GL_TEXTURE_MAG_FILTER = GL_NEAREST")],
      "glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);\n"
      "glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);")
write("Attribute 4 is a per-instance vec3 offset. Make it advance once per instance, then draw 36 vertices "
      "(no indices) `count` times.",
      [(r"glVertexAttribDivisor \( 4 , 1 \)", "glVertexAttribDivisor(4, 1)"),
       (r"glDrawArraysInstanced \( GL_TRIANGLES , 0 , 36 , count \)", "glDrawArraysInstanced(GL_TRIANGLES, 0, 36, count)")],
      "glVertexAttribDivisor(4, 1);\nglDrawArraysInstanced(GL_TRIANGLES, 0, 36, count);",
      "Divisor 0 (the default) advances per vertex; 1 advances once per instance.")
write("After glCompileShader(shader), check whether it compiled, and if not read its log into `char log[512]`.",
      [(r"glGetShaderiv \( shader , GL_COMPILE_STATUS , & \w+ \)", "glGetShaderiv(shader, GL_COMPILE_STATUS, &ok)"),
       (r"if \( ! \w+ \)|if \( \w+ == (GL_FALSE|0) \)", "if (!ok)"),
       (r"glGetShaderInfoLog \( shader , (512|sizeof \( log \)) , [^,]+ , log \)", "glGetShaderInfoLog(shader, 512, nullptr, log)")],
      "GLint ok;\nglGetShaderiv(shader, GL_COMPILE_STATUS, &ok);\nif (!ok) {\n    char log[512];\n"
      "    glGetShaderInfoLog(shader, 512, nullptr, log);\n}",
      "Programs are checked the same way with glGetProgramiv(program, GL_LINK_STATUS, &ok).")
write("Bind framebuffer `fbo`, attach texture `color_tex` (mip level 0) as its first color attachment, and check "
      "that the framebuffer is complete.",
      [(r"glBindFramebuffer \( GL_FRAMEBUFFER , fbo \)", "glBindFramebuffer(GL_FRAMEBUFFER, fbo)"),
       (r"glFramebufferTexture2D \( GL_FRAMEBUFFER , GL_COLOR_ATTACHMENT0 , GL_TEXTURE_2D , color_tex , 0 \)",
        "glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, color_tex, 0)"),
       (r"glCheckFramebufferStatus \( GL_FRAMEBUFFER \) [!=]= GL_FRAMEBUFFER_COMPLETE",
        "glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE")],
      "glBindFramebuffer(GL_FRAMEBUFFER, fbo);\n"
      "glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, color_tex, 0);\n"
      "bool complete = glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;")
write("Skip drawing back faces, with counter-clockwise triangles counted as front-facing.",
      [(r"glEnable \( GL_CULL_FACE \)", "glEnable(GL_CULL_FACE)"), (r"glCullFace \( GL_BACK \)", "glCullFace(GL_BACK)"),
       (r"glFrontFace \( GL_CCW \)", "glFrontFace(GL_CCW)")],
      "glEnable(GL_CULL_FACE);\nglCullFace(GL_BACK);\nglFrontFace(GL_CCW);",
      "GL_BACK and GL_CCW are the defaults, but face culling itself starts off.")
write("Draw everything as wireframe (outlines only), on both sides of each triangle.",
      [(r"glPolygonMode \( GL_FRONT_AND_BACK , GL_LINE \)", "glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)")],
      "glPolygonMode(GL_FRONT_AND_BACK, GL_LINE);", "GL_FILL puts it back.")
write("Only let drawing touch the window rectangle at (`x`, `y`) with size `w` by `h` pixels (a UI panel).",
      [(r"glEnable \( GL_SCISSOR_TEST \)", "glEnable(GL_SCISSOR_TEST)"), (r"glScissor \( x , y , w , h \)", "glScissor(x, y, w, h)")],
      "glEnable(GL_SCISSOR_TEST);\nglScissor(x, y, w, h);",
      "(x, y) is the lower-left corner in window pixels, measured from the bottom like glViewport. glClear is clipped too.")
write("Overwrite `bytes` bytes of the bound GL_ARRAY_BUFFER, starting at byte `offset`, with `data`, without "
      "reallocating the buffer.",
      [(r"glBufferSubData \( GL_ARRAY_BUFFER , offset , bytes , data \)", "glBufferSubData(GL_ARRAY_BUFFER, offset, bytes, data)")],
      "glBufferSubData(GL_ARRAY_BUFFER, offset, bytes, data);",
      "glBufferData would reallocate the whole buffer.",
      forbid=[(r"glBufferData \(", "glBufferData reallocates the buffer")])
write("Draw the transparent pass with `drawTransparent();`: keep testing against the depth buffer, but don't write "
      "to it. Restore depth writes afterwards.",
      [(r"glDepthMask \( GL_FALSE \)[\s\S]*drawTransparent \( \)", "glDepthMask(GL_FALSE) before drawing"),
       (r"drawTransparent \( \)[\s\S]*glDepthMask \( GL_TRUE \)", "glDepthMask(GL_TRUE) after")],
      "glDepthMask(GL_FALSE);\ndrawTransparent();\nglDepthMask(GL_TRUE);",
      "Transparent surfaces still get hidden behind opaque ones, but don't hide each other.",
      forbid=[(r"glDisable \( GL_DEPTH_TEST \)", "disabling the depth test lets walls stop hiding the glass")])

# GLSL
write("Vertex shader: set `gl_Position` from `in vec3 a_position` and the uniforms `u_model`, `u_view`, `u_projection`.",
      [(r"gl_Position = u_projection \* u_view \* u_model \* vec4 \( a_position , 1(\.0?)? \)",
        "gl_Position = u_projection * u_view * u_model * vec4(a_position, 1.0)")],
      "gl_Position = u_projection * u_view * u_model * vec4(a_position, 1.0);",
      "The matrix nearest the vector applies first, and w = 1 marks a point.", glsl=True)
write("Fragment shader: sample `u_texture` at `v_uv` into `vec4 color`, and throw the fragment away if its "
      "alpha is below 0.5.",
      [(r"vec4 color = texture \( u_texture , v_uv \)", "vec4 color = texture(u_texture, v_uv)"),
       (r"if \( color\.a < 0\.5 \) (\{ )?discard", "if (color.a < 0.5) discard;")],
      "vec4 color = texture(u_texture, v_uv);\nif (color.a < 0.5) discard;",
      "Alpha testing: cut-out leaves and fences need no sorting, unlike blending.", glsl=True)
write("`flat in uint v_data` packs a 4-bit field in bits 16-19. Unpack it into `uint face`.",
      [([r"uint face = \( v_data >> 16u? \) & (0xFu?|15u?)", r"uint face = v_data >> 16u? & (0xFu?|15u?)",
         r"uint face = bitfieldExtract \( v_data , 16 , 4 \)"], "uint face = (v_data >> 16u) & 0xFu")],
      "uint face = (v_data >> 16u) & 0xFu;",
      "Shift the field down to bit 0, then mask off everything above its 4 bits.", glsl=True)
write("Fragment shader: Lambert diffuse lighting. Set `float diffuse` from the normal `v_normal` and the direction "
      "to the light `u_light_dir` (normalize both; facing away gives 0).",
      [([r"max \( dot \( normalize \( v_normal \) , normalize \( u_light_dir \) \) , 0(\.0?)? \)",
         r"max \( dot \( normalize \( u_light_dir \) , normalize \( v_normal \) \) , 0(\.0?)? \)",
         r"clamp \( dot \( normalize \( (v_normal|u_light_dir) \) , normalize \( (v_normal|u_light_dir) \) \) , 0(\.0?)? , 1(\.0?)? \)"],
        "max(dot(normalize(v_normal), normalize(u_light_dir)), 0.0)"),
       (r"float diffuse =", "float diffuse = ...")],
      "float diffuse = max(dot(normalize(v_normal), normalize(u_light_dir)), 0.0);",
      "Interpolated normals aren't unit length any more, so normalize them in the fragment shader.", glsl=True)
write("Fragment shader: `color` (a vec3) is in linear light. Apply gamma 2.2 correction to it before output.",
      [([r"pow \( color , vec3 \( 1(\.0?)? / 2\.2 \) \)", r"pow \( color , vec3 \( 0\.45\d* \) \)"],
        "pow(color, vec3(1.0 / 2.2))"), (r"color =|frag_color =", "assigning the result")],
      "color = pow(color, vec3(1.0 / 2.2));",
      "(Or render into a GL_SRGB8_ALPHA8 framebuffer with GL_FRAMEBUFFER_SRGB enabled and let the hardware do it.)",
      glsl=True)
write("Fragment shader: fade `vec3 color` toward `u_fog_color` by the fog amount `fog` (0 = no fog, 1 = all fog).",
      [(r"mix \( color , u_fog_color , fog \)", "mix(color, u_fog_color, fog)")],
      "color = mix(color, u_fog_color, fog);", "mix(a, b, t) = a * (1 - t) + b * t.", glsl=True)
write("Vertex shader: pass `in uint a_data` through to the fragment shader as `v_data`. Declare the output and "
      "assign it.",
      [(r"flat out uint v_data", "flat out uint v_data;"), (r"v_data = a_data", "v_data = a_data;")],
      "flat out uint v_data;\n// in main():\nv_data = a_data;",
      "Integers can't be interpolated, so integer outputs must be flat.", glsl=True)

WRITE = W


# ---------- concepts: pick one (a-d) or a short answer ----------

def choice(question, options, answer, why, hint=None):
    """options: the choices in order; answer: the right one's letter."""
    letters = "abcd"
    lines = "\n".join(f"{letters[i]}) {text}" for i, text in enumerate(options))
    right = options[letters.index(answer)]

    def grade(response):
        typed = response.strip().lower().rstrip(").")
        if typed not in letters[:len(options)] and typed != right.lower():
            return RETRY, f"Type a letter from a to {letters[len(options) - 1]}."
        if typed in (answer, right.lower()):
            return CORRECT, f"Correct! {why}"
        return INCORRECT, f"Incorrect, it's {answer}) {right}. {why}"

    def make():
        return Question(f"{question}\n{lines}\n= ?: ", grade, hint)
    return make


KNOWLEDGE = [
    choice("Which of these does a vertex array object (VAO) store?",
           ["The GL_ARRAY_BUFFER binding itself", "Each attribute's format, enable flag and source buffer, plus the "
            "element buffer binding", "The uniforms of the program in use", "The bound textures"], "b",
           "glVertexAttribPointer records the buffer bound to GL_ARRAY_BUFFER at that moment, so you can unbind "
           "GL_ARRAY_BUFFER afterwards. But unbinding GL_ELEMENT_ARRAY_BUFFER while the VAO is bound removes it "
           "from the VAO."),
    choice("glGetUniformLocation(program, \"u_time\") returns -1. Most likely cause?",
           ["The program isn't in use", "u_time is declared but never affects the output, so the compiler removed it",
            "Uniforms must be set before linking", "The uniform is a float"], "b",
           "Unused uniforms are optimized away (as are misspelled names). glUniform* with location -1 is silently "
           "ignored. glGetUniformLocation doesn't need the program to be in use."),
    choice("You draw glass with glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA). What order is right?",
           ["Any order: the depth test sorts it out", "Transparent first, then opaque",
            "Opaque first, then transparent sorted back to front", "Transparent sorted front to back, then opaque"], "c",
           "Blending mixes with what's already drawn, and isn't commutative. Front-to-back is for opaque geometry, "
           "where it helps the early depth test reject hidden fragments."),
    choice("The far terrain flickers between two overlapping surfaces (z-fighting). Which change helps the most?",
           ["Moving the near plane from 0.01 to 0.5", "Moving the far plane from 1000 to 500",
            "Switching to glDepthFunc(GL_LEQUAL)", "Turning on multisampling"], "a",
           "Perspective depth precision is concentrated near the near plane: the near/far ratio matters, and the near "
           "plane dominates it. (Reversed-Z with a float depth buffer fixes it properly.)"),
    choice("A voxel world far from the origin (x ≈ 3,000,000) has vertices that wobble as the camera moves. Why?",
           ["The depth buffer is too small", "32-bit floats only have about 7 significant digits, so large world "
            "coordinates lose the small offsets", "The view matrix isn't orthonormal", "Mipmapping"], "b",
           "Fix: render relative to the camera: subtract the camera position in double precision on the CPU, so the "
           "GPU only sees small numbers."),
    choice("Distant blocks textured from a texture atlas show thin lines of the neighbouring tiles' colors. Why?",
           ["Depth precision", "Back-face culling", "Mipmapping and linear filtering average texels across tile "
            "borders", "Gamma correction"], "c",
           "Smaller mip levels blend each tile with its neighbours. Fixes: a GL_TEXTURE_2D_ARRAY (one layer per "
           "tile), padding each tile with repeated edge pixels, or limiting the mip levels."),
    choice("What does glVertexAttribDivisor(3, 1) do?",
           ["Halves attribute 3", "Makes attribute 3 advance once per instance instead of once per vertex",
            "Reads attribute 3 from buffer 1", "Uses one component of attribute 3"], "b",
           "Divisor 0 (the default) advances per vertex. Used with glDraw*Instanced for per-instance offsets, colors "
           "and matrices."),
    choice("After the vertex shader, what turns clip coordinates into normalized device coordinates?",
           ["Multiplying by the projection matrix", "Dividing x, y and z by w", "The viewport transform",
            "Rasterization"], "b",
           "The perspective divide. NDC is -1 to 1 on every axis; the viewport transform then maps it to pixels "
           "(and z to 0..1 depth)."),
    choice("You premultiply alpha into your colors (rgb already multiplied by a). Which blend function?",
           ["glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)", "glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA)",
            "glBlendFunc(GL_ONE, GL_ONE)", "glBlendFunc(GL_DST_COLOR, GL_ZERO)"], "b",
           "The source is already scaled by its alpha. Premultiplied alpha also filters correctly at transparent "
           "edges. (GL_ONE, GL_ONE is additive, for glows.)"),
    choice("What's the newest OpenGL version macOS supports?",
           ["3.3", "4.1", "4.5", "4.6"], "b",
           "So no compute shaders (4.3), no direct state access (4.5), no debug output callbacks on macOS. You also "
           "need GLFW_OPENGL_FORWARD_COMPAT for a core profile there."),
    choice("A uniform block uses `layout (std140)`. Where does a `float` declared right after a `vec3` go?",
           ["At the next 16-byte boundary", "In the vec3's last 4 bytes (offset + 12)",
            "Right after the vec3, then the block is padded to 32", "std140 doesn't allow floats"], "b",
           "A vec3 is aligned like a vec4 (16 bytes) but is only 12 bytes long, so a following scalar fills the gap. "
           "It's arrays (each element padded to 16 bytes) and vec3 after vec3 that waste space."),
    choice("Your texture appears upside down. Why, usually?",
           ["The UVs are clamped", "Image files store the top row first, but OpenGL treats the first row uploaded "
            "as v = 0, the bottom", "The texture isn't mipmapped", "The viewport is negative"], "b",
           "Flip at load time (stbi_set_flip_vertically_on_load(true)) or flip v in the UVs."),
    choice("In a fragment shader, what does `discard` (e.g. for alpha-tested leaves) cost?",
           ["Nothing", "It can turn off the early depth test for that shader, so hidden fragments still run",
            "It forces blending on", "It rereads the texture"], "b",
           "The GPU can't write depth before the shader runs if the shader might discard. Draw alpha-tested "
           "geometry after the plain opaque geometry so most of it is already rejected."),
    choice("A cube with per-face normals and UVs, drawn with indices. How many unique vertices does it need?",
           ["8", "24", "36", "12"], "b",
           "Each corner touches three faces with different normals/UVs, so 6 faces × 4 corners = 24 vertices, and "
           "6 × 6 = 36 indices. 8 only works if nothing differs per face."),
    choice("What does the usage hint GL_STATIC_DRAW in glBufferData do?",
           ["Makes the buffer read-only", "Tells the driver how you plan to use the data so it can choose where to "
            "keep it; it doesn't restrict you", "Uploads the data asynchronously", "Locks the buffer to one VAO"], "b",
           "STATIC: set once, draw many times. DYNAMIC: changed often. STREAM: set once, drawn a few times."),
    choice("Inside a fragment shader, what is gl_FragCoord.xy?",
           ["The UV coordinate", "The fragment's window position in pixels (centers at .5), from the bottom-left",
            "NDC in -1..1", "The world position"], "b",
           "Its z is the depth that will be written (0..1), and its w is 1 / clip w."),
]


def s(question, answers, why, hint=None):
    return lambda: short_question(question, answers, why, hint)


SHORT = [
    s("Which GLSL qualifier must an integer `out` from the vertex shader (and the matching `in`) have?",
      ["flat"], "Integers can't be interpolated across a triangle, so they come from one vertex (the provoking vertex)."),
    s("Which glDepthFunc lets a fragment pass when its depth equals the stored depth (e.g. a second pass over the "
      "same geometry, or a skybox drawn at depth 1.0)?", ["GL_LEQUAL", "LEQUAL"],
      "The default is GL_LESS, which fails on equal depths."),
    s("Which enum do you pass to glGetProgramiv to check that a program linked?", ["GL_LINK_STATUS"],
      "Shaders use GL_COMPILE_STATUS with glGetShaderiv."),
    s("Which call draws indexed geometry many times, once per instance?", ["glDrawElementsInstanced"],
      "glDrawElementsInstanced(mode, count, type, offset, instance_count); gl_InstanceID counts the instances."),
    s("What does glGetUniformLocation return for a name that isn't an active uniform?", ["-1"],
      "And glUniform* with location -1 does nothing (no error)."),
    s("Which call reads a vertex attribute so the shader gets integers rather than floats?",
      ["glVertexAttribIPointer"], "For uint/int/uvec/ivec inputs. glVertexAttribLPointer is the double version."),
    s("What's the w component of a direction vector (as opposed to a point) in homogeneous coordinates?", ["0", "0.0"],
      "With w = 0 the translation column of a matrix has no effect."),
    s("Which GLSL built-in gives the index of the current instance in an instanced draw?",
      ["gl_InstanceID"], "Starts at 0 (gl_VertexID is the per-vertex counterpart)."),
    s("Which glfw call turns on vsync (one buffer swap per monitor refresh)?",
      ["glfwSwapInterval(1)", "glfwSwapInterval(1);"], "0 swaps as fast as possible (and tears)."),
    s("Which texture wrap mode stops a sprite's edge from sampling the opposite edge?",
      ["GL_CLAMP_TO_EDGE"], "GL_REPEAT (the default) wraps around, so linear filtering at an edge blends in the "
      "other side."),
]


# ---------- numbers the GPU sees ----------
def grade_value(answer, why):
    """Whole numbers (bytes, offsets, counts) must be exact; fractions (uv, NDC) can be rounded."""
    if float(answer) != int(answer):
        return lambda response: numeric.grade_number(response, float(answer), why)

    def grade(response):
        typed = response.strip().lower().replace(",", "").removesuffix("bytes").strip()
        try:
            value = int(typed, 16) if typed.startswith("0x") else float(numeric.parse_number(typed))
        except Exception:
            return RETRY, "Type a whole number."
        if value == int(answer):
            return CORRECT, f"Correct! {why}"
        return INCORRECT, f"Incorrect: the answer is {int(answer)}. {why}"
    return grade



FIELDS = [  # (C++ member, GL type and count as written, bytes)
    ("float x, y, z;", "position: 3 floats", 12),
    ("float nx, ny, nz;", "normal: 3 floats", 12),
    ("float u, v;", "uv: 2 floats", 8),
    ("uint16_t u, v;  // half floats", "uv: 2 half floats", 4),
    ("uint8_t r, g, b, a;", "color: 4 normalized bytes", 4),
    ("uint32_t data;", "packed data: 1 uint", 4),
]


def vertex_layout_question():
    picked = [FIELDS[0]] + random.sample(FIELDS[1:], random.randint(2, 3))
    picked = [FIELDS[0]] + sorted(picked[1:], key=FIELDS.index)
    code = "struct Vertex {\n" + "\n".join(f"    {member}" for member, _, _ in picked) + "\n};"
    offsets, total = [], 0
    for _, _, size in picked:
        offsets.append(total)
        total += size
    if random.random() < 0.4:
        answer, ask = total, "What stride (in bytes) goes to glVertexAttribPointer?"
        why = " + ".join(str(size) for *_, size in picked) + f" = {total} bytes (every member is 4-byte aligned, so no padding)."
    else:
        k = random.randrange(1, len(picked))
        answer = offsets[k]
        ask = f"What byte offset goes to glVertexAttribPointer for the {picked[k][1].split(':')[0]}?"
        why = f"It starts after {' + '.join(str(size) for *_, size in picked[:k])} = {answer} bytes."
    prompt = f"{code_block(code, 'cpp', numbered=False)}\n{ask}\n= ?: "
    return Question(prompt, grade_value(answer, why), "Add up the sizes of the members before it.")


STD140 = {"float": (4, 4), "int": (4, 4), "vec2": (8, 8), "vec3": (12, 16), "vec4": (16, 16), "mat4": (64, 16),
          "float[2]": (32, 16), "vec3[2]": (32, 16)}


def std140_question():
    names = iter(["u_time", "u_light", "u_tint", "u_fog", "u_scale", "u_offset", "u_view", "u_sun"])
    members = [(t, next(names)) for t in random.sample(list(STD140), 4)]
    if random.random() < 0.6:  # the classic: a vec3 followed by a float
        members[1:3] = [("vec3", "u_color"), ("float", "u_alpha")]
    offset, rows = 0, []
    for t, name in members:
        size, align = STD140[t]
        offset = -(-offset // align) * align
        rows.append((t, name, offset))
        offset += size
    t, name, answer = rows[-1]
    decl = "\n".join(f"    {ty.split('[')[0]} {n}{'[' + ty.split('[')[1] if '[' in ty else ''};" for ty, n, _ in rows)
    code = f"layout (std140) uniform Frame {{\n{decl}\n}};"
    steps = "; ".join(f"{n} at {o}" for _, n, o in rows)
    why = (f"{steps}. std140: float 4 bytes, vec2 aligned to 8, vec3/vec4/mat4 aligned to 16 (vec3 is 12 long), "
           f"array elements padded to 16.")
    prompt = f"{code_block(code, 'glsl', numbered=False)}\nWhat's the byte offset of {name}?\n= ?: "
    return Question(prompt, grade_value(answer, why),
                    "Round each member's start up to its alignment: vec3 and vec4 to 16, vec2 to 8.")


def bits_question():
    data = random.getrandbits(32)
    width = random.choice([4, 4, 8])
    shift = random.choice(range(0, 32 - width + 1, 4))
    mask = (1 << width) - 1
    answer = (data >> shift) & mask
    expr = f"(data >> {shift}u) & 0x{mask:X}u"
    shifted = data >> shift
    digits = width // 4
    why = (f"Shifting right by {shift} drops the last {shift // 4} hex digit{'s' * (shift != 4)}: 0x{shifted:X}; "
           f"& 0x{mask:X} keeps the last {digits}: 0x{answer:0{digits}X} = {answer}.")
    prompt = (f"uint data = 0x{data:08X}u;\nWhat's `{expr}` (in decimal)?\n= ?: ")
    return Question(prompt, grade_value(answer, why),
                    "Each hex digit is 4 bits: shifting by 4 drops one digit from the right.")


def atlas_question():
    tile, count = random.choice([(16, 16), (12, 15), (32, 8), (16, 8)])
    size = tile * count
    column = random.randint(1, count - 1)
    answer = column * tile / size
    why = f"u = {column} × {tile} / {size} = {column}/{count} ≈ {answer:.4f} (the left edge of the tile)."
    prompt = (f"A {size} x {size} pixel texture atlas holds {tile} x {tile} tiles. What's the u coordinate of the left "
              f"edge of the tile in column {column} (columns start at 0)?\n= ?: ")
    return Question(prompt, grade_value(answer, why), "u is a fraction of the atlas width.")


def index_count_question():
    n = random.choice([8, 16, 32])
    if random.random() < 0.5:
        quads = 6 * n * n
        what, answer = random.choice([("indices", quads * 6), ("vertices", quads * 4)])
        why = (f"Only the outside is exposed: 6 faces × {n}² = {quads} quads; each quad is 4 vertices and 6 indices "
               f"(two triangles).")
        prompt = (f"A solid {n} x {n} x {n} chunk of blocks is meshed so only faces touching air are drawn (the chunk "
                  f"is surrounded by air). How many {what} does the indexed mesh have?\n= ?: ")
    else:
        quads = 6 * n ** 3
        what, answer = random.choice([("indices", quads * 6), ("triangles", quads * 2)])
        why = f"6 faces for each of {n}³ = {n ** 3} blocks = {quads} quads, 2 triangles and 6 indices each."
        prompt = (f"A naive mesher draws all 6 faces of every block in a solid {n} x {n} x {n} chunk. How many {what}?\n= ?: ")
    return Question(prompt, grade_value(answer, why), "Count quads first: 4 vertices, 6 indices each.")


def viewport_question():
    width, height = random.choice([(800, 600), (1280, 720), (1920, 1080), (1024, 768)])
    axis = random.choice(["x", "y"])
    ndc = random.choice([-0.75, -0.5, -0.25, 0.25, 0.5, 0.75, 0.0])
    size = width if axis == "x" else height
    answer = (ndc + 1) / 2 * size
    why = f"window {axis} = (ndc + 1) / 2 × {size} = ({ndc:g} + 1) / 2 × {size} = {answer:g}."
    edge = "left" if axis == "x" else "bottom"
    prompt = (f"glViewport(0, 0, {width}, {height}). A vertex lands at NDC {axis} = {ndc:g}. What's its window {axis} "
              f"in pixels (from the {edge})?\n= ?: ")
    return Question(prompt, grade_value(answer, why), "NDC runs from -1 to 1 across the viewport.")


def divide_question():
    w = random.choice([2, 4, 5, 8, 10])
    x, y, z = (random.randint(-2 * w, 2 * w) for _ in range(3))
    axis = random.choice("xyz")
    value = {"x": x, "y": y, "z": z}[axis]
    answer = value / w
    inside = all(-w <= c <= w for c in (x, y, z))
    why = f"NDC {axis} = {value} / {w} = {answer:g}. ({'Inside' if inside else 'Outside'} the view volume: every NDC coordinate must be in -1..1.)"
    prompt = f"A vertex shader outputs gl_Position = ({x}, {y}, {z}, {w}). What's its NDC {axis}?\n= ?: "
    return Question(prompt, grade_value(answer, why), "The perspective divide.")


NUMBERS = [vertex_layout_question, vertex_layout_question, std140_question, std140_question, bits_question,
           atlas_question, index_count_question, viewport_question, divide_question]


# ---------- mode entry point ----------

def opengl_question():
    kind = random.choices(["bug", "write", "concept", "short", "numbers", "fill", "scratch", "loop", "order"],
                          weights=[3, 4, 2, 1, 3, 5, 6, 4, 3])[0]
    if kind == "fill":
        return fill_question()
    if kind == "scratch":
        return scratch_question()
    if kind == "loop":
        return loop_question()
    if kind == "order":
        return order_question()
    if kind == "bug":
        return bug()
    if kind == "write":
        return pick(WRITE)
    if kind == "concept":
        return pick(KNOWLEDGE)
    if kind == "short":
        return pick(SHORT)
    return pick(NUMBERS)


if __name__ == "__main__":
    ask_in_terminal(opengl_question())
