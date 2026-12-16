"""Complete scripts: whole OpenGL programs to read, open in "Try code" and run (the camera view shows what they
draw). Each one is checked to draw the same frame on the desktop (real OpenGL) and the web (WebGL2 replay)."""

SCRIPTS = [  # (title, what it shows, language, code)
    ('Hello triangle', 'The smallest complete program: a VBO, a VAO, two shaders.', "cpp", r"""// Hello triangle: the smallest complete OpenGL program.
// One VBO with three positions and colors, one VAO describing them, one shader program.
#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <iostream>

const char* VERTEX = R"(#version 330 core
layout (location = 0) in vec2 a_position;
layout (location = 1) in vec3 a_color;
out vec3 v_color;  // interpolated across the triangle
void main() {
    v_color = a_color;
    gl_Position = vec4(a_position, 0.0, 1.0);  // already in NDC (-1..1): no matrices yet
})";

const char* FRAGMENT = R"(#version 330 core
in vec3 v_color;
out vec4 frag_color;
void main() {
    frag_color = vec4(v_color, 1.0);
})";

GLuint compile(GLenum type, const char* source) {
    GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &source, nullptr);
    glCompileShader(shader);
    GLint ok;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[512];
        glGetShaderInfoLog(shader, 512, nullptr, log);
        std::cout << log << "\n";
    }
    return shader;
}

int main() {
    glfwInit();
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);  // needed on macOS
    GLFWwindow* window = glfwCreateWindow(640, 480, "triangle", nullptr, nullptr);
    glfwMakeContextCurrent(window);
    gladLoadGLLoader((GLADloadproc)glfwGetProcAddress);

    float vertices[] = {
        // x      y      r     g     b
        -0.6f, -0.5f,  1.0f, 0.3f, 0.3f,
         0.6f, -0.5f,  0.3f, 1.0f, 0.3f,
         0.0f,  0.6f,  0.3f, 0.4f, 1.0f,
    };
    GLuint vao, vbo;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);  // the VAO records the attribute setup below
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 5 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 5 * sizeof(float), (void*)(2 * sizeof(float)));
    glEnableVertexAttribArray(1);

    GLuint program = glCreateProgram();
    GLuint vs = compile(GL_VERTEX_SHADER, VERTEX), fs = compile(GL_FRAGMENT_SHADER, FRAGMENT);
    glAttachShader(program, vs);
    glAttachShader(program, fs);
    glLinkProgram(program);
    glDeleteShader(vs);  // the program keeps what it needs
    glDeleteShader(fs);

    while (!glfwWindowShouldClose(window)) {
        glClearColor(0.11f, 0.12f, 0.14f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        glUseProgram(program);
        glBindVertexArray(vao);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glfwSwapBuffers(window);
        glfwPollEvents();
    }
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteProgram(program);
    glfwTerminate();
}
"""),
    ('Textured quad', 'A texture made in code, nearest filtering, an index buffer.', "cpp", r"""// A textured quad: a texture made in code (a pixel-art checkerboard), sampled with nearest filtering,
// and drawn as two triangles from an index buffer (4 vertices, 6 indices).
#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <vector>

const char* VERTEX = R"(#version 330 core
layout (location = 0) in vec2 a_position;
layout (location = 1) in vec2 a_uv;
out vec2 v_uv;
void main() {
    v_uv = a_uv;
    gl_Position = vec4(a_position, 0.0, 1.0);
})";

const char* FRAGMENT = R"(#version 330 core
in vec2 v_uv;
uniform sampler2D u_texture;
out vec4 frag_color;
void main() {
    frag_color = texture(u_texture, v_uv);
})";

GLuint makeProgram() {
    GLuint program = glCreateProgram();
    GLuint vs = glCreateShader(GL_VERTEX_SHADER), fs = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(vs, 1, &VERTEX, nullptr);
    glShaderSource(fs, 1, &FRAGMENT, nullptr);
    glCompileShader(vs);
    glCompileShader(fs);
    glAttachShader(program, vs);
    glAttachShader(program, fs);
    glLinkProgram(program);
    return program;
}

int main() {
    glfwInit();
    GLFWwindow* window = glfwCreateWindow(640, 480, "texture", nullptr, nullptr);
    glfwMakeContextCurrent(window);
    gladLoadGLLoader((GLADloadproc)glfwGetProcAddress);

    // 16 x 16 RGBA pixels: two shades of stone in a checkerboard, with a darker border
    const int N = 16;
    std::vector<unsigned char> pixels(N * N * 4);
    for (int y = 0; y < N; ++y)
        for (int x = 0; x < N; ++x) {
            bool border = x == 0 || y == 0 || x == N - 1 || y == N - 1;
            bool light = (x / 4 + y / 4) % 2 == 0;
            unsigned char shade = border ? 60 : light ? 170 : 120;
            unsigned char* p = &pixels[(y * N + x) * 4];
            p[0] = shade; p[1] = shade; p[2] = static_cast<unsigned char>(shade + 20); p[3] = 255;
        }
    GLuint texture;
    glGenTextures(1, &texture);
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, N, N, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);  // crisp pixels, no blur
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);

    float vertices[] = {
        // x      y     u     v   (uv runs to 2: the texture repeats twice)
        -0.7f, -0.7f, 0.0f, 0.0f,
         0.7f, -0.7f, 2.0f, 0.0f,
         0.7f,  0.7f, 2.0f, 2.0f,
        -0.7f,  0.7f, 0.0f, 2.0f,
    };
    unsigned int indices[] = {0, 1, 2, 2, 3, 0};
    GLuint vao, vbo, ebo;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);
    glGenBuffers(1, &ebo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);  // recorded in the VAO
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(indices), indices, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), (void*)(2 * sizeof(float)));
    glEnableVertexAttribArray(1);

    GLuint program = makeProgram();
    while (!glfwWindowShouldClose(window)) {
        glClearColor(0.11f, 0.12f, 0.14f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        glUseProgram(program);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, texture);
        glUniform1i(glGetUniformLocation(program, "u_texture"), 0);  // the sampler reads unit 0
        glBindVertexArray(vao);
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, 0);
        glfwSwapBuffers(window);
        glfwPollEvents();
    }
    glfwTerminate();
}
"""),
    ('Camera and a cube', 'Perspective and lookAt with glm, indices, the depth test.', "cpp", r"""// A camera looking at a cube: glm's perspective and lookAt matrices, 8 shared corners drawn with
// 36 indices, and the depth test so near faces hide far ones.
#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

const char* VERT = R"(#version 330 core
layout (location = 0) in vec3 a_position;
layout (location = 1) in vec3 a_color;
uniform mat4 u_mvp;
out vec3 v_color;
void main() {
    v_color = a_color;
    gl_Position = u_mvp * vec4(a_position, 1.0);
})";
const char* FRAG = R"(#version 330 core
in vec3 v_color;
uniform float u_light = 1.0;
out vec4 frag_color;
void main() { frag_color = vec4(v_color * u_light, 1.0); })";

GLuint compile(GLenum type, const char* src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok; glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) { char log[512]; glGetShaderInfoLog(s, 512, nullptr, log); std::cout << log; }
    return s;
}

int main() {
    glfwInit();
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    GLFWwindow* window = glfwCreateWindow(800, 600, "cube", nullptr, nullptr);
    glfwMakeContextCurrent(window);
    gladLoadGLLoader((GLADloadproc)glfwGetProcAddress);

    float v[] = {  // 8 corners: position, color
        -1,-1,-1, 0,0,0,  1,-1,-1, 1,0,0,  1,1,-1, 1,1,0,  -1,1,-1, 0,1,0,
        -1,-1, 1, 0,0,1,  1,-1, 1, 1,0,1,  1,1, 1, 1,1,1,  -1,1, 1, 0,1,1 };
    unsigned idx[] = {0,1,2, 2,3,0, 4,5,6, 6,7,4, 0,4,7, 7,3,0, 1,5,6, 6,2,1, 3,2,6, 6,7,3, 0,1,5, 5,4,0};
    GLuint vao, vbo, ebo;
    glGenVertexArrays(1, &vao); glBindVertexArray(vao);
    glGenBuffers(1, &vbo); glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(v), v, GL_STATIC_DRAW);
    glGenBuffers(1, &ebo); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(idx), idx, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(1);

    GLuint program = glCreateProgram();
    glAttachShader(program, compile(GL_VERTEX_SHADER, VERT));
    glAttachShader(program, compile(GL_FRAGMENT_SHADER, FRAG));
    glLinkProgram(program);

    glm::mat4 proj = glm::perspective(glm::radians(60.0f), 800.0f / 600.0f, 0.1f, 100.0f);
    glm::mat4 view = glm::lookAt(glm::vec3(3, 2.5f, 4), glm::vec3(0), glm::vec3(0, 1, 0));
    glm::mat4 model = glm::rotate(glm::mat4(1.0f), glm::radians(20.0f), glm::vec3(0, 1, 0));
    glm::mat4 mvp = proj * view * model;
    glEnable(GL_DEPTH_TEST);
    while (!glfwWindowShouldClose(window)) {
        glClearColor(0.1f, 0.12f, 0.15f, 1);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glUseProgram(program);
        glUniformMatrix4fv(glGetUniformLocation(program, "u_mvp"), 1, GL_FALSE, glm::value_ptr(mvp));
        glBindVertexArray(vao);
        glDrawElements(GL_TRIANGLES, 36, GL_UNSIGNED_INT, 0);
        glfwSwapBuffers(window);
        glfwPollEvents();
    }
    std::cout << "done\n";
    glfwTerminate();
}
"""),
    ('Lit sphere', 'Normals, the normal matrix, Blinn-Phong lighting, gamma.', "cpp", r"""// A lit sphere: normals, a model matrix, Blinn-Phong lighting (ambient + diffuse + specular) in world
// space, and gamma correction at the end. The normal matrix keeps normals right under any model matrix.
#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <cmath>
#include <vector>

const char* VERTEX = R"(#version 330 core
layout (location = 0) in vec3 a_position;
layout (location = 1) in vec3 a_normal;
uniform mat4 u_model, u_view, u_projection;
uniform mat3 u_normal_matrix;  // transpose(inverse(mat3(model)))
out vec3 v_world;
out vec3 v_normal;
void main() {
    vec4 world = u_model * vec4(a_position, 1.0);
    v_world = world.xyz;
    v_normal = u_normal_matrix * a_normal;
    gl_Position = u_projection * u_view * world;
})";

const char* FRAGMENT = R"(#version 330 core
in vec3 v_world;
in vec3 v_normal;
uniform vec3 u_light_dir;  // toward the light
uniform vec3 u_eye;
uniform vec3 u_albedo;
out vec4 frag_color;
void main() {
    vec3 n = normalize(v_normal);  // interpolated normals aren't unit length
    vec3 l = normalize(u_light_dir);
    vec3 h = normalize(l + normalize(u_eye - v_world));
    float diffuse = max(dot(n, l), 0.0);
    float specular = pow(max(dot(n, h), 0.0), 64.0) * step(0.0, dot(n, l));
    vec3 linear = u_albedo * (0.08 + diffuse) + vec3(0.6) * specular;
    frag_color = vec4(pow(linear, vec3(1.0 / 2.2)), 1.0);  // linear light -> sRGB-ish
})";

GLuint makeProgram() {
    GLuint program = glCreateProgram();
    GLuint vs = glCreateShader(GL_VERTEX_SHADER), fs = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(vs, 1, &VERTEX, nullptr);
    glShaderSource(fs, 1, &FRAGMENT, nullptr);
    glCompileShader(vs);
    glCompileShader(fs);
    glAttachShader(program, vs);
    glAttachShader(program, fs);
    glLinkProgram(program);
    return program;
}

int main() {
    glfwInit();
    GLFWwindow* window = glfwCreateWindow(640, 480, "sphere", nullptr, nullptr);
    glfwMakeContextCurrent(window);
    gladLoadGLLoader((GLADloadproc)glfwGetProcAddress);

    // a UV sphere: rings of latitude x segments of longitude; on a unit sphere the normal is the position
    const int RINGS = 32, SEGMENTS = 48;
    std::vector<float> vertices;
    std::vector<unsigned int> indices;
    for (int r = 0; r <= RINGS; ++r)
        for (int s = 0; s <= SEGMENTS; ++s) {
            float theta = glm::pi<float>() * r / RINGS, phi = 2 * glm::pi<float>() * s / SEGMENTS;
            glm::vec3 p(std::sin(theta) * std::cos(phi), std::cos(theta), std::sin(theta) * std::sin(phi));
            vertices.insert(vertices.end(), {p.x, p.y, p.z, p.x, p.y, p.z});
        }
    for (int r = 0; r < RINGS; ++r)
        for (int s = 0; s < SEGMENTS; ++s) {
            unsigned a = r * (SEGMENTS + 1) + s, b = a + SEGMENTS + 1;
            indices.insert(indices.end(), {a, a + 1, b, b, a + 1, b + 1});
        }

    GLuint vao, vbo, ebo;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, vertices.size() * sizeof(float), vertices.data(), GL_STATIC_DRAW);
    glGenBuffers(1, &ebo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.size() * sizeof(unsigned int), indices.data(), GL_STATIC_DRAW);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(1);

    GLuint program = makeProgram();
    glm::vec3 eye(0, 0.6f, 3.2f);
    glm::mat4 model = glm::scale(glm::mat4(1.0f), glm::vec3(1.0f, 1.0f, 1.0f));
    glm::mat3 normal_matrix = glm::transpose(glm::inverse(glm::mat3(model)));
    glm::mat4 view = glm::lookAt(eye, glm::vec3(0, 0, 0), glm::vec3(0, 1, 0));
    glm::mat4 projection = glm::perspective(glm::radians(45.0f), 640.0f / 480.0f, 0.1f, 50.0f);

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_CULL_FACE);  // the triangles wind counter-clockwise seen from outside
    while (!glfwWindowShouldClose(window)) {
        glClearColor(0.05f, 0.06f, 0.08f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glUseProgram(program);
        glUniformMatrix4fv(glGetUniformLocation(program, "u_model"), 1, GL_FALSE, glm::value_ptr(model));
        glUniformMatrix4fv(glGetUniformLocation(program, "u_view"), 1, GL_FALSE, glm::value_ptr(view));
        glUniformMatrix4fv(glGetUniformLocation(program, "u_projection"), 1, GL_FALSE, glm::value_ptr(projection));
        glUniformMatrix3fv(glGetUniformLocation(program, "u_normal_matrix"), 1, GL_FALSE, glm::value_ptr(normal_matrix));
        glUniform3f(glGetUniformLocation(program, "u_light_dir"), -0.5f, 0.8f, 0.6f);
        glUniform3fv(glGetUniformLocation(program, "u_eye"), 1, glm::value_ptr(eye));
        glUniform3f(glGetUniformLocation(program, "u_albedo"), 0.85f, 0.25f, 0.2f);
        glBindVertexArray(vao);
        glDrawElements(GL_TRIANGLES, indices.size(), GL_UNSIGNED_INT, 0);
        glfwSwapBuffers(window);
        glfwPollEvents();
    }
    glfwTerminate();
}
"""),
    ('Instanced cubes', '100 cubes in one draw call with glVertexAttribDivisor.', "cpp", r"""// Instancing: one cube mesh drawn 100 times in a single draw call. Each instance reads its own
// offset and color from a second buffer, because glVertexAttribDivisor(n, 1) advances it per instance.
#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <cmath>
#include <vector>

const char* VERTEX = R"(#version 330 core
layout (location = 0) in vec3 a_position;
layout (location = 1) in vec3 a_normal;
layout (location = 2) in vec3 a_offset;  // per instance
layout (location = 3) in vec3 a_color;   // per instance
uniform mat4 u_view_projection;
out vec3 v_color;
void main() {
    float light = 0.55 + 0.45 * max(dot(a_normal, normalize(vec3(0.4, 1.0, 0.3))), 0.0);
    v_color = a_color * light;
    gl_Position = u_view_projection * vec4(a_position * 0.4 + a_offset, 1.0);
})";

const char* FRAGMENT = R"(#version 330 core
in vec3 v_color;
out vec4 frag_color;
void main() { frag_color = vec4(v_color, 1.0); })";

GLuint makeProgram() {
    GLuint program = glCreateProgram();
    GLuint vs = glCreateShader(GL_VERTEX_SHADER), fs = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(vs, 1, &VERTEX, nullptr);
    glShaderSource(fs, 1, &FRAGMENT, nullptr);
    glCompileShader(vs);
    glCompileShader(fs);
    glAttachShader(program, vs);
    glAttachShader(program, fs);
    glLinkProgram(program);
    return program;
}

int main() {
    glfwInit();
    GLFWwindow* window = glfwCreateWindow(640, 480, "instancing", nullptr, nullptr);
    glfwMakeContextCurrent(window);
    gladLoadGLLoader((GLADloadproc)glfwGetProcAddress);

    // a unit cube: 6 faces x 4 corners (each face has its own normal), 36 indices
    std::vector<float> cube;  // x y z nx ny nz
    std::vector<unsigned int> indices;
    glm::vec3 normals[6] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    for (glm::vec3 n : normals) {
        glm::vec3 a = std::abs(n.y) > 0.5f ? glm::vec3(1, 0, 0) : glm::vec3(0, 1, 0);
        glm::vec3 b = glm::cross(n, a);
        unsigned base = cube.size() / 6;
        for (glm::vec2 s : {glm::vec2(-1, -1), glm::vec2(1, -1), glm::vec2(1, 1), glm::vec2(-1, 1)}) {
            glm::vec3 p = n + a * s.x + b * s.y;
            cube.insert(cube.end(), {p.x, p.y, p.z, n.x, n.y, n.z});
        }
        for (unsigned k : {0u, 1u, 2u, 2u, 3u, 0u}) indices.push_back(base + k);
    }

    // per instance: offset (3 floats) and color (3 floats) on a 10 x 10 grid, heights from a wave
    std::vector<float> instances;
    for (int x = 0; x < 10; ++x)
        for (int z = 0; z < 10; ++z) {
            float h = std::sin(x * 0.7f) + std::cos(z * 0.6f);
            instances.insert(instances.end(), {x - 4.5f, h, z - 4.5f, 0.3f + x * 0.07f, 0.5f + h * 0.2f, 1.0f - z * 0.07f});
        }

    GLuint vao, vbo, ebo, ibo;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, cube.size() * sizeof(float), cube.data(), GL_STATIC_DRAW);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(1);
    glGenBuffers(1, &ebo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.size() * sizeof(unsigned int), indices.data(), GL_STATIC_DRAW);

    glGenBuffers(1, &ibo);  // the instance buffer
    glBindBuffer(GL_ARRAY_BUFFER, ibo);
    glBufferData(GL_ARRAY_BUFFER, instances.size() * sizeof(float), instances.data(), GL_STATIC_DRAW);
    glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(2);
    glVertexAttribDivisor(2, 1);  // once per instance, not per vertex
    glVertexAttribPointer(3, 3, GL_FLOAT, GL_FALSE, 6 * sizeof(float), (void*)(3 * sizeof(float)));
    glEnableVertexAttribArray(3);
    glVertexAttribDivisor(3, 1);

    GLuint program = makeProgram();
    glm::mat4 projection = glm::perspective(glm::radians(50.0f), 640.0f / 480.0f, 0.1f, 100.0f);
    glm::mat4 view = glm::lookAt(glm::vec3(9, 8, 11), glm::vec3(0, 0, 0), glm::vec3(0, 1, 0));
    glm::mat4 view_projection = projection * view;

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_CULL_FACE);
    while (!glfwWindowShouldClose(window)) {
        glClearColor(0.11f, 0.12f, 0.14f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glUseProgram(program);
        glUniformMatrix4fv(glGetUniformLocation(program, "u_view_projection"), 1, GL_FALSE, glm::value_ptr(view_projection));
        glBindVertexArray(vao);
        glDrawElementsInstanced(GL_TRIANGLES, indices.size(), GL_UNSIGNED_INT, 0, 100);
        glfwSwapBuffers(window);
        glfwPollEvents();
    }
    glfwTerminate();
}
"""),
    ('Transparency', 'Opaque first, then glass sorted back to front.', "cpp", r"""// Transparency: opaque things first, then glass panes sorted back to front, blended with
// GL_SRC_ALPHA / GL_ONE_MINUS_SRC_ALPHA, still depth-tested but not writing depth.
#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <algorithm>
#include <vector>

const char* VERTEX = R"(#version 330 core
layout (location = 0) in vec3 a_position;
uniform mat4 u_mvp;
void main() { gl_Position = u_mvp * vec4(a_position, 1.0); })";

const char* FRAGMENT = R"(#version 330 core
uniform vec4 u_color;
out vec4 frag_color;
void main() { frag_color = u_color; })";

GLuint makeProgram() {
    GLuint program = glCreateProgram();
    GLuint vs = glCreateShader(GL_VERTEX_SHADER), fs = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(vs, 1, &VERTEX, nullptr);
    glShaderSource(fs, 1, &FRAGMENT, nullptr);
    glCompileShader(vs);
    glCompileShader(fs);
    glAttachShader(program, vs);
    glAttachShader(program, fs);
    glLinkProgram(program);
    return program;
}

struct Pane { glm::vec3 position; glm::vec4 color; };

int main() {
    glfwInit();
    GLFWwindow* window = glfwCreateWindow(640, 480, "blending", nullptr, nullptr);
    glfwMakeContextCurrent(window);
    gladLoadGLLoader((GLADloadproc)glfwGetProcAddress);

    float quad[] = {-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, -1, 0, 1, 1, 0, -1, 1, 0};  // a 2 x 2 square, facing +z
    GLuint vao, vbo;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(quad), quad, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * sizeof(float), (void*)0);
    glEnableVertexAttribArray(0);

    GLuint program = makeProgram();
    GLint mvp_at = glGetUniformLocation(program, "u_mvp"), color_at = glGetUniformLocation(program, "u_color");
    glm::vec3 eye(2.2f, 1.6f, 6.0f);
    glm::mat4 view_projection = glm::perspective(glm::radians(45.0f), 640.0f / 480.0f, 0.1f, 50.0f) *
                                glm::lookAt(eye, glm::vec3(0, 0, -1), glm::vec3(0, 1, 0));
    std::vector<Pane> panes = {{{-0.8f, 0.0f, 0.5f}, {1.0f, 0.3f, 0.3f, 0.5f}},
                               {{0.0f, 0.2f, -0.8f}, {0.3f, 1.0f, 0.4f, 0.5f}},
                               {{0.8f, -0.1f, -2.0f}, {0.3f, 0.5f, 1.0f, 0.5f}}};

    auto draw = [&](glm::mat4 model, glm::vec4 color) {
        glUniformMatrix4fv(mvp_at, 1, GL_FALSE, glm::value_ptr(view_projection * model));
        glUniform4fv(color_at, 1, glm::value_ptr(color));
        glDrawArrays(GL_TRIANGLES, 0, 6);
    };

    glEnable(GL_DEPTH_TEST);
    while (!glfwWindowShouldClose(window)) {
        glClearColor(0.11f, 0.12f, 0.14f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glUseProgram(program);
        glBindVertexArray(vao);

        // 1. opaque: a floor and a back wall
        glDisable(GL_BLEND);
        glDepthMask(GL_TRUE);
        draw(glm::scale(glm::rotate(glm::translate(glm::mat4(1.0f), glm::vec3(0, -1.2f, -1)), glm::radians(-90.0f), glm::vec3(1, 0, 0)), glm::vec3(3.0f)), {0.35f, 0.33f, 0.3f, 1.0f});
        draw(glm::scale(glm::translate(glm::mat4(1.0f), glm::vec3(0, 0.6f, -4)), glm::vec3(3.0f, 1.8f, 1.0f)), {0.55f, 0.5f, 0.45f, 1.0f});

        // 2. transparent: farthest first, testing depth but not writing it
        std::sort(panes.begin(), panes.end(), [&](const Pane& a, const Pane& b) {
            return glm::distance(eye, a.position) > glm::distance(eye, b.position);
        });
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glDepthMask(GL_FALSE);
        for (const Pane& pane : panes)
            draw(glm::scale(glm::translate(glm::mat4(1.0f), pane.position), glm::vec3(0.7f)), pane.color);
        glDepthMask(GL_TRUE);

        glfwSwapBuffers(window);
        glfwPollEvents();
    }
    glfwTerminate();
}
"""),
    ('Voxel world', 'Packed vertex data, a uniform block, render to texture.', "cpp", r"""// A tiny voxel world, the techniques a block game uses: a packed uint per vertex (glVertexAttribIPointer,
// unpacked with & in the shader), a std140 uniform block for the camera, a mipmapped pixel texture,
// and rendering into a framebuffer texture first so a second pass can add a vignette.
#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <vector>

struct Vertex { float x, y, z, u, v; uint32_t data; };  // data bits 0-3: face tint index

const char* VERT = R"(#version 330 core
layout (location = 0) in vec3 a_position;
layout (location = 1) in vec2 a_uv;
layout (location = 2) in uint a_data;
layout (std140) uniform Camera { mat4 u_view; mat4 u_projection; };
uniform mat4 u_model = mat4(1.0);
out vec2 v_uv;
flat out uint v_data;
void main() {
    v_uv = a_uv; v_data = a_data;
    gl_Position = u_projection * u_view * u_model * vec4(a_position, 1.0);
})";
const char* FRAG = R"(#version 330 core
in vec2 v_uv;
flat in uint v_data;
uniform sampler2D u_texture;
uniform vec3 u_tints[3];
out vec4 frag_color;
void main() {
    uint face = v_data & 0xFu;
    frag_color = vec4(texture(u_texture, v_uv).rgb * u_tints[face], 1.0);
})";
const char* POST_V = R"(#version 330 core
layout (location = 0) in vec2 a_pos;
out vec2 v_uv;
void main() { v_uv = a_pos * 0.5 + 0.5; gl_Position = vec4(a_pos, 0.0, 1.0); })";
const char* POST_F = R"(#version 330 core
in vec2 v_uv;
uniform sampler2D u_scene;
out vec4 frag_color;
void main() {
    vec3 c = texture(u_scene, v_uv).rgb;
    float vignette = 1.0 - 0.6 * length(v_uv - 0.5);
    frag_color = vec4(c * vignette, 1.0);
})";

GLuint program(const char* v, const char* f) {
    GLuint p = glCreateProgram();
    for (auto [type, src] : {std::pair{GL_VERTEX_SHADER, v}, std::pair{GL_FRAGMENT_SHADER, f}}) {
        GLuint s = glCreateShader(type);
        glShaderSource(s, 1, &src, nullptr);
        glCompileShader(s);
        glAttachShader(p, s);
    }
    glLinkProgram(p);
    return p;
}

void face(std::vector<Vertex>& vs, std::vector<unsigned>& is, glm::vec3 o, glm::vec3 a, glm::vec3 b, uint32_t tint) {
    unsigned base = vs.size();
    glm::vec3 c[4] = {o, o + a, o + a + b, o + b};
    float uv[4][2] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    for (int i = 0; i < 4; ++i) vs.push_back({c[i].x, c[i].y, c[i].z, uv[i][0], uv[i][1], tint});
    for (unsigned k : {0u, 1u, 2u, 2u, 3u, 0u}) is.push_back(base + k);
}

int main() {
    glfwInit();
    GLFWwindow* window = glfwCreateWindow(640, 400, "voxels", nullptr, nullptr);
    glfwMakeContextCurrent(window);
    gladLoadGLLoader((GLADloadproc)glfwGetProcAddress);

    std::vector<Vertex> vs; std::vector<unsigned> is;
    for (int x = -3; x <= 3; ++x) for (int z = -3; z <= 3; ++z) {
        int h = (x * x + z * z) % 3;
        for (int y = 0; y <= h; ++y) {
            glm::vec3 p(x, y, z);
            face(vs, is, p + glm::vec3(0, 1, 1), glm::vec3(1, 0, 0), glm::vec3(0, 0, -1), 0);  // top
            face(vs, is, p + glm::vec3(0, 0, 1), glm::vec3(1, 0, 0), glm::vec3(0, 1, 0), 1);   // +z side
            face(vs, is, p + glm::vec3(1, 0, 1), glm::vec3(0, 0, -1), glm::vec3(0, 1, 0), 2);  // +x side
        }
    }
    GLuint vao, vbo, ebo;
    glGenVertexArrays(1, &vao); glBindVertexArray(vao);
    glGenBuffers(1, &vbo); glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, vs.size() * sizeof(Vertex), vs.data(), GL_STATIC_DRAW);
    glGenBuffers(1, &ebo); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, is.size() * sizeof(unsigned), is.data(), GL_STATIC_DRAW);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)0); glEnableVertexAttribArray(0);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)offsetof(Vertex, u)); glEnableVertexAttribArray(1);
    glVertexAttribIPointer(2, 1, GL_UNSIGNED_INT, sizeof(Vertex), (void*)offsetof(Vertex, data)); glEnableVertexAttribArray(2);

    unsigned char pixels[8 * 8 * 4];  // a grassy checker
    for (int i = 0; i < 64; ++i) { bool on = ((i % 8) + (i / 8)) % 2; pixels[i*4] = on ? 120 : 90; pixels[i*4+1] = on ? 200 : 160; pixels[i*4+2] = 80; pixels[i*4+3] = 255; }
    GLuint tex; glGenTextures(1, &tex); glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 8, 8, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
    glGenerateMipmap(GL_TEXTURE_2D);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

    // render the scene into a texture, then draw it to the screen with a vignette
    GLuint fbo, scene, depth;
    glGenFramebuffers(1, &fbo); glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glGenTextures(1, &scene); glBindTexture(GL_TEXTURE_2D, scene);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 640, 400, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, scene, 0);
    glGenRenderbuffers(1, &depth); glBindRenderbuffer(GL_RENDERBUFFER, depth);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, 640, 400);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depth);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) std::cout << "fbo incomplete\n";

    GLuint world = program(VERT, FRAG), post = program(POST_V, POST_F);
    glm::mat4 cam[2] = {glm::lookAt(glm::vec3(8, 7, 9), glm::vec3(0, 0, 0), glm::vec3(0, 1, 0)),
                        glm::perspective(glm::radians(45.0f), 640.0f / 400.0f, 0.1f, 100.0f)};
    GLuint ubo; glGenBuffers(1, &ubo); glBindBuffer(GL_UNIFORM_BUFFER, ubo);
    glBufferData(GL_UNIFORM_BUFFER, sizeof(cam), cam, GL_STATIC_DRAW);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, ubo);
    glUniformBlockBinding(world, glGetUniformBlockIndex(world, "Camera"), 0);

    float quad[] = {-1, -1, 1, -1, 1, 1, -1, -1, 1, 1, -1, 1};
    GLuint qvao, qvbo; glGenVertexArrays(1, &qvao); glBindVertexArray(qvao);
    glGenBuffers(1, &qvbo); glBindBuffer(GL_ARRAY_BUFFER, qvbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(quad), quad, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), (void*)0); glEnableVertexAttribArray(0);

    while (!glfwWindowShouldClose(window)) {
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glEnable(GL_DEPTH_TEST); glEnable(GL_CULL_FACE);
        glClearColor(0.55f, 0.75f, 0.95f, 1); glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glUseProgram(world);
        float tints[] = {1, 1, 1, 0.8f, 0.8f, 0.8f, 0.6f, 0.6f, 0.6f};
        glUniform3fv(glGetUniformLocation(world, "u_tints"), 3, tints);
        glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, tex);
        glUniform1i(glGetUniformLocation(world, "u_texture"), 0);
        glBindVertexArray(vao);
        glDrawElements(GL_TRIANGLES, is.size(), GL_UNSIGNED_INT, 0);

        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glDisable(GL_DEPTH_TEST);
        glUseProgram(post);
        glBindTexture(GL_TEXTURE_2D, scene);
        glUniform1i(glGetUniformLocation(post, "u_scene"), 0);
        glBindVertexArray(qvao);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glfwSwapBuffers(window);
        glfwPollEvents();
    }
    std::cout << is.size() / 6 << " quads\n";
}
"""),
]
