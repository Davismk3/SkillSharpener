"""A small interpreter for the C++ that OpenGL drill answers are written in: arithmetic with C++ rules (int / int
truncates, so 3 / 16 is 0), glm vectors and matrices, loops, ifs, arrays and std::vector, and the GL calls that
matter for checking (uniforms and draws are recorded, everything else is noted and ignored).

It lets the OpenGL mode check what your code *does* (which cubes it draws, where, in what color; which numbers an
array really holds) instead of how it's spelled. It is not a full C++: no classes, pointers or templates of your own.

    run(code, env)        -> Interp after running the statements (interp.draws, interp.vars)
    evaluate(expr, env)   -> the value of one expression
    numbers(text)         -> the numbers in an initializer list like {0.0f, 1.0f / 16, ...}
"""
import math
import re


class CppError(Exception):
    """Code we couldn't read or run, with a message for the player."""


# ---------- values ----------

class Vec:
    def __init__(self, c):
        self.c = [float(x) for x in c]

    def copy(self):
        return Vec(self.c)

    def __len__(self):
        return len(self.c)

    def __repr__(self):
        return f"vec{len(self.c)}({', '.join(fmt(x) for x in self.c)})"

    def __eq__(self, other):
        return isinstance(other, Vec) and self.c == other.c


SWIZZLE = {"x": 0, "y": 1, "z": 2, "w": 3, "r": 0, "g": 1, "b": 2, "a": 3, "s": 0, "t": 1, "p": 2, "q": 3}


class Mat:
    """Column-major like glm: cols[i] is column i."""

    def __init__(self, cols):
        self.cols = [list(map(float, col)) for col in cols]

    @staticmethod
    def identity(n=4, d=1.0):
        return Mat([[d if r == c else 0.0 for r in range(n)] for c in range(n)])

    def copy(self):
        return Mat(self.cols)

    def __repr__(self):
        return "mat" + str(len(self.cols))


class Column:
    """m[i]: a view of one column (m[i][j] = ... changes the matrix)."""

    def __init__(self, mat, i):
        self.mat, self.i = mat, i


class Elem(float):
    """m[i][j]: a float that remembers its matrix, so &m[0][0] points at the matrix."""
    mat = None


class Array:
    """C arrays and std::vector."""

    def __init__(self, items, kind="float"):
        self.items, self.kind = list(items), kind

    def copy(self):
        return Array([copy(x) for x in self.items], self.kind)

    def __repr__(self):
        return f"[{', '.join(map(repr, self.items))}]"


class Uniform:
    """What glGetUniformLocation returns: remembers the uniform's name."""

    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f'location of "{self.name}"'


class Obj:
    """Something the code was given but we don't model (a shader object, a window): methods are recorded."""

    def __init__(self, name):
        self.name = name


def copy(v):
    return v.copy() if isinstance(v, (Vec, Mat, Array)) else v


def fmt(x):
    if isinstance(x, float):
        return f"{x:.4f}".rstrip("0").rstrip(".") if abs(x - round(x)) > 1e-9 else str(int(round(x)))
    return str(x)


# ---------- tokens ----------

TOKEN = re.compile(r"""
    (?P<space>\s+)
  | (?P<number>(0[xX][0-9a-fA-F]+|(\d+\.\d*|\.\d+|\d+)([eE][-+]?\d+)?)[uUlLfF]*)
  | (?P<string>"([^"\\]|\\.)*")
  | (?P<char>'([^'\\]|\\.)')
  | (?P<name>[A-Za-z_]\w*(\s*::\s*[A-Za-z_]\w*)*)
  | (?P<op><<=|>>=|\+\+|--|\+=|-=|\*=|/=|%=|&=|\|=|\^=|==|!=|<=|>=|&&|\|\||<<|>>|->|::|[-+*/%<>=!~&|^?:;,.(){}\[\]])
""", re.VERBOSE)

NAMESPACES = ("std::", "glm::")
TEMPLATED = {"static_cast", "reinterpret_cast", "pi", "two_pi", "half_pi", "vector", "array", "make_pair"}
KEYWORDS = {"for", "while", "do", "if", "else", "return", "break", "continue", "true", "false", "nullptr",
            "sizeof", "const", "constexpr", "static", "unsigned", "signed", "volatile", "inline", "auto", "struct"}
QUALIFIERS = {"const", "constexpr", "static", "volatile", "inline"}
INT_TYPES = {"int", "unsigned", "long", "short", "size_t", "GLuint", "GLint", "GLsizei", "GLenum", "uint32_t",
             "int32_t", "uint8_t", "int64_t", "uint64_t", "char", "unsigned int", "GLushort", "GLubyte"}
FLOAT_TYPES = {"float", "double", "GLfloat", "GLdouble"}
SIZES = {"float": 4, "double": 8, "int": 4, "unsigned": 4, "unsigned int": 4, "GLfloat": 4, "GLuint": 4, "GLint": 4,
         "char": 1, "unsigned char": 1, "GLubyte": 1, "short": 2, "GLushort": 2, "uint32_t": 4, "int32_t": 4,
         "uint8_t": 1, "bool": 1, "vec2": 8, "vec3": 12, "vec4": 16, "mat4": 64, "mat3": 36, "double": 8}


def strip_comments(code):
    """Remove // and /* */ comments (not inside strings)."""
    return re.sub(r'"([^"\\]|\\.)*"|//[^\n]*|/\*.*?\*/', lambda m: m.group() if m.group().startswith('"') else " ",
                  code, flags=re.S)


def tokenize(code):
    code = strip_comments(code)
    out, i = [], 0
    while i < len(code):
        m = TOKEN.match(code, i)
        if not m:
            raise CppError(f"I can't read this part: {code[i:i + 20]!r}")
        i = m.end()
        kind = m.lastgroup
        if kind == "space":
            continue
        text = m.group()
        if kind == "name":
            text = re.sub(r"\s+", "", text)
            for ns in NAMESPACES:
                while text.startswith(ns):
                    text = text[len(ns):]
            text = text.split("::")[-1]
        out.append((kind, text))
    out.append(("end", ""))
    return out


def parse_number(text):
    t = text.rstrip("uUlLfF") if not text.lower().startswith("0x") else text.rstrip("uUlL")
    if t.lower().startswith("0x"):
        return int(t, 16)
    if re.fullmatch(r"\d+", t) and not text.rstrip("uUlL").lower().endswith("f"):
        return int(t)
    return float(t)


# ---------- parser (expressions -> tuples) ----------

BINARY = {"||": 4, "&&": 5, "|": 6, "^": 7, "&": 8, "==": 9, "!=": 9, "<": 10, ">": 10, "<=": 10, ">=": 10,
          "<<": 11, ">>": 11, "+": 12, "-": 12, "*": 13, "/": 13, "%": 13}
ASSIGN = {"=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="}


class Parser:
    def __init__(self, tokens):
        self.t, self.i = tokens, 0

    def peek(self, k=0):
        return self.t[min(self.i + k, len(self.t) - 1)]

    def at(self, text, k=0):
        kind, t = self.peek(k)
        return t == text and kind in ("op", "name")

    def take(self, text=None):
        tok = self.peek()
        if text is not None and tok[1] != text:
            got = tok[1] or "the end"
            raise CppError(f"expected '{text}' but found '{got}'")
        self.i += 1
        return tok

    # expressions
    def expression(self):  # with the comma operator
        e = self.assignment()
        while self.at(","):
            self.take()
            e = ("comma", e, self.assignment())
        return e

    def assignment(self):
        left = self.conditional()
        if self.peek()[1] in ASSIGN and self.peek()[0] == "op":
            op = self.take()[1]
            right = self.brace_or_assignment()
            return ("assign", op, left, right)
        return left

    def brace_or_assignment(self):
        return self.braces() if self.at("{") else self.assignment()

    def braces(self):
        self.take("{")
        items = []
        while not self.at("}"):
            items.append(self.brace_or_assignment())
            if not self.at("}"):
                self.take(",")
        self.take("}")
        return ("init", items)

    def conditional(self):
        c = self.binary(4)
        if self.at("?"):
            self.take()
            a = self.assignment()
            self.take(":")
            b = self.assignment()
            return ("cond", c, a, b)
        return c

    def binary(self, level):
        left = self.unary()
        while True:
            kind, op = self.peek()
            prec = BINARY.get(op) if kind == "op" else None
            if prec is None or prec < level:
                return left
            self.take()
            right = self.binary(prec + 1)
            left = ("and", left, right) if op == "&&" else ("or", left, right) if op == "||" else ("bin", op, left, right)

    def is_cast(self):
        # (float) x, (GLfloat)x, (void*)0, (unsigned int) x
        if not self.at("("):
            return False
        j = 1
        while self.peek(j)[0] == "name" and self.peek(j)[1] in INT_TYPES | FLOAT_TYPES | {"void", "bool", "const"}:
            j += 1
        while self.peek(j)[1] == "*":
            j += 1
        return j > 1 and self.peek(j)[1] == ")"

    def unary(self):
        kind, t = self.peek()
        if kind == "op" and t in ("-", "+", "!", "~", "&", "*"):
            self.take()
            return ("unary", t, self.unary())
        if kind == "op" and t in ("++", "--"):
            self.take()
            return ("prefix", t, self.unary())
        if self.is_cast():
            self.take("(")
            words = []
            while not self.at(")"):
                words.append(self.take()[1])
            self.take(")")
            return ("cast", " ".join(w for w in words if w != "const"), self.unary())
        if kind == "name" and t == "sizeof":
            self.take()
            self.take("(")
            words = []
            depth = 0
            while not (self.at(")") and depth == 0):
                if self.at("("):
                    depth += 1
                if self.at(")"):
                    depth -= 1
                words.append(self.take()[1])
            self.take(")")
            return ("sizeof", " ".join(words))
        return self.postfix(self.primary())

    def primary(self):
        kind, t = self.take()
        if kind == "number":
            return ("num", parse_number(t))
        if kind == "string":
            return ("str", t[1:-1])
        if kind == "char":
            return ("num", ord(t[1:-1][-1]))
        if kind == "name":
            if t in ("true", "false"):
                return ("num", t == "true")
            if t in ("nullptr", "NULL"):
                return ("num", 0)
            if t in TEMPLATED and self.at("<"):
                args = self.template_args()
                return ("name", t, args)
            return ("name", t)
        if t == "(":
            e = self.expression()
            self.take(")")
            return e
        if t == "{":
            self.i -= 1
            return self.braces()
        raise CppError(f"unexpected '{t or 'end of code'}'")

    def template_args(self):
        self.take("<")
        depth, words = 1, []
        while depth:
            kind, t = self.take()
            if kind == "end":
                raise CppError("unclosed <")
            if t == "<":
                depth += 1
            elif t == ">":
                depth -= 1
                if not depth:
                    break
            elif t == ">>":
                depth -= 2
                if depth <= 0:
                    break
            words.append(t)
        return " ".join(words)

    def postfix(self, e):
        while True:
            if self.at("("):
                self.take()
                args = []
                while not self.at(")"):
                    args.append(self.brace_or_assignment())
                    if not self.at(")"):
                        self.take(",")
                self.take(")")
                e = ("call", e, args)
            elif self.at("{") and e[0] == "name" and is_type_name(e[1]):  # glm::vec3{1, 2, 3}
                e = ("call", e, self.braces()[1])
            elif self.at("["):
                self.take()
                index = self.expression()
                self.take("]")
                e = ("index", e, index)
            elif self.at(".") or self.at("->"):
                self.take()
                e = ("member", e, self.take()[1])
            elif self.at("++") or self.at("--"):
                e = ("postfix", self.take()[1], e)
            else:
                return e

    # statements
    def type_ahead(self):
        """If a declaration starts here, return (type text, tokens it spans), else None."""
        j, words = 0, []
        while self.peek(j)[0] == "name" and self.peek(j)[1] in QUALIFIERS:
            j += 1
        kind, t = self.peek(j)
        if kind != "name" or (t in KEYWORDS and t not in ("auto", "unsigned", "signed")):
            return None
        words.append(t)
        j += 1
        while t in ("unsigned", "signed", "long", "short") and self.peek(j)[0] == "name" and self.peek(j)[1] in (
                "int", "char", "long", "short"):
            t = self.peek(j)[1]
            words.append(t)
            j += 1
        if self.peek(j)[1] == "<":  # vector<vec3>
            depth, k = 0, j
            while True:
                tt = self.peek(k)[1]
                if tt == "<":
                    depth += 1
                elif tt == ">":
                    depth -= 1
                elif tt == ">>":
                    depth -= 2
                elif self.peek(k)[0] == "end" or tt in (";", "{", "="):
                    return None
                k += 1
                if depth <= 0:
                    break
            inner = " ".join(x[1] for x in self.t[self.i + j + 1:self.i + k - 1])
            words.append(f"<{inner}>")
            j = k
        if self.peek(j)[0] == "name" and self.peek(j)[1] in QUALIFIERS:
            j += 1
        while self.peek(j)[1] in ("&", "*", "&&"):
            j += 1
        if self.peek(j)[0] == "name" and self.peek(j)[1] not in KEYWORDS:
            return " ".join(words), j
        return None

    def statement(self):
        kind, t = self.peek()
        if t == "{" and kind == "op":
            self.take()
            body = []
            while not self.at("}"):
                if self.peek()[0] == "end":
                    raise CppError("a { is never closed with }")
                body.append(self.statement())
            self.take("}")
            return ("block", body)
        if t == ";" and kind == "op":
            self.take()
            return ("block", [])
        if kind == "name":
            if t == "for":
                return self.for_statement()
            if t == "while":
                self.take()
                self.take("(")
                cond = self.expression()
                self.take(")")
                return ("while", cond, self.statement())
            if t == "do":
                self.take()
                body = self.statement()
                self.take("while")
                self.take("(")
                cond = self.expression()
                self.take(")")
                self.take(";")
                return ("do", body, cond)
            if t == "if":
                self.take()
                self.take("(")
                cond = self.expression()
                self.take(")")
                then = self.statement()
                other = None
                if self.at("else"):
                    self.take()
                    other = self.statement()
                return ("if", cond, then, other)
            if t in ("break", "continue"):
                self.take()
                self.take(";")
                return (t,)
            if t == "return":
                self.take()
                value = None if self.at(";") else self.expression()
                self.take(";")
                return ("return", value)
        decl = self.type_ahead()
        if decl:
            s = self.declaration(decl)
            self.take(";")
            return s
        e = self.expression()
        self.take(";")
        return ("expr", e)

    def declaration(self, decl):
        typ, j = decl
        self.i += j
        items = []
        while True:
            while self.at("&") or self.at("*") or self.at("&&"):
                self.take()
            name = self.take()[1]
            size, value = None, None
            if self.at("["):
                self.take()
                size = ("num", -1) if self.at("]") else self.expression()
                self.take("]")
                while self.at("["):  # 2D arrays: read as flat
                    self.take()
                    if not self.at("]"):
                        self.expression()
                    self.take("]")
            if self.at("="):
                self.take()
                value = self.brace_or_assignment()
            elif self.at("{"):
                value = self.braces()
                if size is None:
                    value = ("call", ("name", typ), value[1]) if is_type_name(typ) else (
                        value[1][0] if value[1] else None)
            elif self.at("("):
                self.take()
                args = []
                while not self.at(")"):
                    args.append(self.assignment())
                    if not self.at(")"):
                        self.take(",")
                self.take(")")
                value = ("call", ("name", typ), args)
            items.append((name, size, value))
            if self.at(","):
                self.take()
                continue
            return ("decl", typ, items)

    def for_statement(self):
        self.take("for")
        self.take("(")
        # range-for: for (auto& p : positions)
        depth, j = 0, 0
        while True:
            kind, t = self.peek(j)
            if kind == "end":
                break
            if t == "(":
                depth += 1
            elif t == ")":
                if depth == 0:
                    break
                depth -= 1
            elif t == ";" and depth == 0:
                break
            elif t == ":" and depth == 0:
                decl = self.type_ahead()
                if decl:
                    self.i += decl[1]
                    while self.at("&") or self.at("*"):
                        self.take()
                    name = self.take()[1]
                    self.take(":")
                    seq = self.brace_or_assignment()
                    self.take(")")
                    return ("range", decl[0], name, seq, self.statement())
            j += 1
        init = None
        if not self.at(";"):
            decl = self.type_ahead()
            init = self.declaration(decl) if decl else ("expr", self.expression())
        self.take(";")
        cond = None if self.at(";") else self.expression()
        self.take(";")
        step = None if self.at(")") else self.expression()
        self.take(")")
        return ("for", init, cond, step, self.statement())

    def program(self):
        out = []
        while self.peek()[0] != "end":
            out.append(self.statement())
        return out


def is_type_name(t):
    return t in VEC_SIZES or t in ("mat3", "mat4", "mat2") or t in INT_TYPES or t in FLOAT_TYPES or t == "bool"


VEC_SIZES = {"vec2": 2, "vec3": 3, "vec4": 4, "ivec2": 2, "ivec3": 3, "ivec4": 4, "uvec2": 2, "uvec3": 3,
             "uvec4": 4, "dvec3": 3, "fvec3": 3}


# ---------- interpreter ----------

class Break(Exception):
    pass


class Continue(Exception):
    pass


class Return(Exception):
    def __init__(self, value):
        self.value = value


class Interp:
    MAX_STEPS = 200_000

    def __init__(self, env=None):
        self.scopes = [dict(env or {})]
        self.types = [{}]
        self.steps = 0
        self.uniforms = {}  # uniform name -> value, as last set
        self.draws = []     # one per draw call: {"call", "args", "uniforms", "vao", "program", "texture"}
        self.calls = []     # every GL call: (name, args)
        self.state = {"vao": None, "program": None, "texture": None}

    # variables
    def lookup(self, name):
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        if name in CONSTANTS:
            return CONSTANTS[name]
        if name.startswith("GL_"):
            return name  # enums stay as their names
        raise CppError(f"'{name}' isn't defined")

    def type_of(self, name):
        for scope in reversed(self.types):
            if name in scope:
                return scope[name]
        return None

    def set(self, name, value):
        for scope, types in zip(reversed(self.scopes), reversed(self.types)):
            if name in scope:
                scope[name] = convert(value, types.get(name))
                return
        raise CppError(f"'{name}' is assigned before it's declared")

    def tick(self):
        self.steps += 1
        if self.steps > self.MAX_STEPS:
            raise CppError("the code ran too long (an endless loop?)")

    # statements
    def run(self, statements):
        for s in statements:
            self.execute(s)

    def block(self, body, setup=None):
        self.scopes.append({})
        self.types.append({})
        try:
            if setup:
                setup()
            for s in body:
                self.execute(s)
        finally:
            self.scopes.pop()
            self.types.pop()

    def execute(self, s):
        self.tick()
        kind = s[0]
        if kind == "block":
            self.block(s[1])
        elif kind == "expr":
            self.eval(s[1])
        elif kind == "decl":
            self.declare(s)
        elif kind == "if":
            if truth(self.eval(s[1])):
                self.block([s[2]])
            elif s[3] is not None:
                self.block([s[3]])
        elif kind == "while":
            while truth(self.eval(s[1])):
                self.tick()
                try:
                    self.block([s[2]])
                except Break:
                    break
                except Continue:
                    continue
        elif kind == "do":
            while True:
                self.tick()
                try:
                    self.block([s[1]])
                except Break:
                    break
                except Continue:
                    pass
                if not truth(self.eval(s[2])):
                    break
        elif kind == "for":
            _, init, cond, step, body = s
            self.scopes.append({})
            self.types.append({})
            try:
                if init:
                    self.execute(init)
                while cond is None or truth(self.eval(cond)):
                    self.tick()
                    try:
                        self.block([body])
                    except Break:
                        break
                    except Continue:
                        pass
                    if step is not None:
                        self.eval(step)
            finally:
                self.scopes.pop()
                self.types.pop()
        elif kind == "range":
            _, typ, name, seq, body = s
            items = self.eval(seq)
            items = items.items if isinstance(items, Array) else items.c if isinstance(items, Vec) else \
                items[1] if isinstance(items, tuple) else items
            if not isinstance(items, list):
                raise CppError("a range-for needs an array or vector to loop over")
            for item in list(items):
                self.tick()
                try:
                    self.block([body], lambda item=item: self.bind(name, typ, copy(item)))
                except Break:
                    break
                except Continue:
                    pass
        elif kind in ("break", "continue"):
            raise Break() if kind == "break" else Continue()
        elif kind == "return":
            raise Return(None if s[1] is None else self.eval(s[1]))
        else:
            raise CppError(f"can't run {kind}")

    def bind(self, name, typ, value):
        self.scopes[-1][name] = convert(value, typ)
        self.types[-1][name] = typ

    def declare(self, s):
        _, typ, items = s
        for name, size, value in items:
            if size is not None:  # array
                n = self.eval(size)
                vals = []
                if value is not None:
                    if value[0] != "init":
                        raise CppError(f"{name}[] needs a {{...}} list")
                    vals = [self.eval(v) for v in flatten_init(value)]
                    if typ in VEC_SIZES and vals and not isinstance(vals[0], Vec):
                        k = VEC_SIZES[typ]
                        vals = [Vec(vals[i:i + k]) for i in range(0, len(vals), k)]
                if isinstance(n, int) and n >= 0:
                    vals += [zero(typ)] * (n - len(vals))
                self.bind(name, None, Array([convert(v, typ) for v in vals], typ))
                continue
            if value is None:
                v = zero(typ)
            elif value[0] == "init":
                v = self.construct(typ, [self.eval(x) for x in value[1]])
            else:
                v = self.eval(value)
            if isinstance(v, (Vec, Mat, Array)):
                v = v.copy()
            self.bind(name, typ, v)

    def construct(self, typ, args):
        if typ.startswith("vector") or typ.startswith("array"):
            inner = typ[typ.find("<") + 1:-1] if "<" in typ else "float"
            inner = inner.split(",")[0].strip()
            return Array([convert(a, inner) for a in args], inner)
        if typ in VEC_SIZES or typ.startswith("mat"):
            return call_builtin(self, typ, args)
        return args[0] if args else zero(typ)

    # expressions
    def eval(self, e):
        kind = e[0]
        if kind == "num" or kind == "str":
            return e[1]
        if kind == "name":
            if len(e) > 2:  # pi<float>
                return CONSTANTS.get(e[1], 0)
            return self.lookup(e[1])
        if kind == "init":
            return Array([self.eval(x) for x in e[1]])
        if kind == "comma":
            self.eval(e[1])
            return self.eval(e[2])
        if kind == "and":
            return truth(self.eval(e[1])) and truth(self.eval(e[2]))
        if kind == "or":
            return truth(self.eval(e[1])) or truth(self.eval(e[2]))
        if kind == "cond":
            return self.eval(e[2]) if truth(self.eval(e[1])) else self.eval(e[3])
        if kind == "bin":
            return binop(e[1], self.eval(e[2]), self.eval(e[3]))
        if kind == "unary":
            op, x = e[1], e[2]
            if op == "&":
                v = self.eval(x)
                if isinstance(v, Elem) and v.mat is not None:
                    return v.mat
                return v  # &vertices[0], &model: the thing itself
            v = self.eval(x)
            if op == "-":
                return binop("*", -1, v) if isinstance(v, (Vec, Mat)) else -v
            if op == "+":
                return v
            if op == "!":
                return not truth(v)
            if op == "~":
                return ~int(v)
            return v  # *p
        if kind == "cast":
            return convert(self.eval(e[2]), e[1].replace("*", "").strip() or "void")
        if kind == "sizeof":
            words = e[1]
            if words in SIZES:
                return SIZES[words]
            try:
                v = self.lookup(words)
            except CppError:
                raise CppError(f"I don't know sizeof({words})")
            if isinstance(v, Array):
                return len(v.items) * SIZES.get(v.kind, 4)
            if isinstance(v, Vec):
                return 4 * len(v.c)
            return 4
        if kind in ("prefix", "postfix"):
            old = self.eval(e[2])
            new = binop("+" if e[1] == "++" else "-", old, 1)
            self.assign(e[2], new)
            return new if kind == "prefix" else old
        if kind == "assign":
            _, op, target, value = e
            v = self.eval(value) if value[0] != "init" else self.eval_init_for(target, value)
            if op != "=":
                v = binop(op[:-1], self.eval(target), v)
            self.assign(target, copy(v))
            return v
        if kind == "index":
            container, i = self.eval(e[1]), self.eval(e[2])
            if not isinstance(i, (int, bool)):
                raise CppError(f"an index must be a whole number, not {fmt(i)}")
            if isinstance(container, Array):
                if not 0 <= i < len(container.items):
                    raise CppError(f"index {i} is out of range (size {len(container.items)})")
                return container.items[i]
            if isinstance(container, Vec):
                return container.c[i]
            if isinstance(container, Mat):
                return Column(container, i)
            if isinstance(container, Column):
                v = Elem(container.mat.cols[container.i][i])
                v.mat = container.mat
                return v
            raise CppError("indexing something that isn't an array")
        if kind == "member":
            obj, name = self.eval(e[1]), e[2]
            if isinstance(obj, Vec):
                if all(ch in SWIZZLE for ch in name):
                    idx = [SWIZZLE[ch] for ch in name]
                    if max(idx) >= len(obj.c):
                        raise CppError(f".{name} doesn't exist on a vec{len(obj.c)}")
                    return obj.c[idx[0]] if len(idx) == 1 else Vec([obj.c[k] for k in idx])
            return ("method", obj, name)
        if kind == "call":
            return self.call(e[1], [a for a in e[2]])
        raise CppError(f"can't evaluate {kind}")

    def eval_init_for(self, target, value):
        current = self.eval(target)
        args = [self.eval(x) for x in value[1]]
        if isinstance(current, Vec):
            return Vec(args)
        if isinstance(current, Array):
            return Array(args, current.kind)
        return args[0] if args else 0

    def assign(self, target, value):
        kind = target[0]
        if kind == "name":
            self.set(target[1], value)
        elif kind == "index":
            container, i = self.eval(target[1]), self.eval(target[2])
            if isinstance(container, Array):
                if not 0 <= i < len(container.items):
                    raise CppError(f"index {i} is out of range (size {len(container.items)})")
                container.items[i] = convert(value, container.kind)
            elif isinstance(container, Vec):
                container.c[i] = float(value)
            elif isinstance(container, Column):
                container.mat.cols[container.i][i] = float(value)
            elif isinstance(container, Mat):
                container.cols[i] = list(value.c)
            else:
                raise CppError("can't assign into that")
        elif kind == "member":
            obj = self.eval(target[1])
            if isinstance(obj, Vec) and all(ch in SWIZZLE for ch in target[2]):
                vals = value.c if isinstance(value, Vec) else [value]
                for k, ch in enumerate(target[2]):
                    obj.c[SWIZZLE[ch]] = float(vals[k] if len(vals) > 1 else vals[0])
            else:
                raise CppError(f"can't assign to .{target[2]}")
        elif kind == "unary" and target[1] == "*":
            self.assign(target[2], value)
        else:
            raise CppError("the left side of = must be a variable")

    def call(self, fn, arg_exprs):
        if fn[0] == "member":
            obj = self.eval(fn[1])
            name = fn[2]
            args = [self.eval(a) for a in arg_exprs]
            if isinstance(obj, Array):
                if name in ("push_back", "emplace_back"):
                    item = args[0] if len(args) == 1 else call_builtin(self, obj.kind, args)
                    obj.items.append(convert(copy(item), obj.kind))
                    return None
                if name == "size":
                    return len(obj.items)
                if name in ("clear",):
                    obj.items.clear()
                    return None
                if name in ("reserve", "shrink_to_fit"):
                    return None
                if name == "back":
                    return obj.items[-1]
                if name == "front":
                    return obj.items[0]
                if name == "data":
                    return obj
                if name == "empty":
                    return not obj.items
            # shader.setMat4("model", model), shader.use()
            if name.lower().startswith("set") and args and isinstance(args[0], str):
                self.uniforms[args[0]] = copy(args[1] if len(args) == 2 else Vec(args[1:]))
                self.calls.append((name, args))
                return None
            self.calls.append((name, args))
            return None
        if fn[0] != "name":
            raise CppError("calling something that isn't a function")
        name = fn[1]
        if name in ("static_cast", "reinterpret_cast"):
            return convert(self.eval(arg_exprs[0]), fn[2] if len(fn) > 2 else "float")
        args = [self.eval(a) for a in arg_exprs]
        for scope in reversed(self.scopes):
            if name in scope and callable(scope[name]):
                return scope[name](*args)
        return call_builtin(self, name, args)

    # GL calls
    def gl(self, name, args):
        self.calls.append((name, args))
        if name == "glGetUniformLocation":
            return Uniform(args[1])
        if name.startswith("glUniformMatrix"):
            loc = uniform_name(args[0])
            self.uniforms[loc] = copy(args[3])
            return None
        if name.startswith("glUniform"):
            loc = uniform_name(args[0])
            if name.endswith("v"):
                self.uniforms[loc] = copy(args[2])
            else:
                vals = args[1:]
                self.uniforms[loc] = vals[0] if len(vals) == 1 else Vec(vals)
            return None
        if name == "glBindVertexArray":
            self.state["vao"] = args[0]
        elif name == "glUseProgram":
            self.state["program"] = args[0]
        elif name == "glBindTexture":
            self.state["texture"] = args[1]
        elif name.startswith("glDraw"):
            self.draws.append({"call": name, "args": args, "uniforms": {k: copy(v) for k, v in self.uniforms.items()},
                               **dict(self.state)})
        return 0


def uniform_name(loc):
    return loc.name if isinstance(loc, Uniform) else loc


def flatten_init(e):
    if e[0] != "init":
        return [e]
    out = []
    for x in e[1]:
        out += flatten_init(x)
    return out


def truth(v):
    if isinstance(v, (Vec, Mat, Array)):
        return True
    return bool(v)


def zero(typ):
    if typ in VEC_SIZES:
        return Vec([0] * VEC_SIZES[typ])
    if typ and typ.startswith("mat"):
        return Mat.identity(int(typ[3]) if len(typ) > 3 and typ[3].isdigit() else 4)
    if typ and (typ.startswith("vector") or typ.startswith("array")):
        inner = typ[typ.find("<") + 1:-1] if "<" in typ else "float"
        return Array([], inner.split(",")[0].strip())
    if typ in FLOAT_TYPES:
        return 0.0
    return 0


def convert(v, typ):
    """C++ conversion on assignment/initialization."""
    if typ is None or typ == "auto" or isinstance(v, (str, Uniform, Obj, tuple)) or callable(v):
        return v
    base = typ.replace("unsigned ", "") if typ.startswith("unsigned ") else typ
    if typ in INT_TYPES or base in INT_TYPES:
        if isinstance(v, (Vec, Mat, Array)):
            raise CppError(f"can't store a {v!r} in an {typ}")
        if isinstance(v, float):
            if math.isnan(v) or math.isinf(v):
                raise CppError("converting infinity/NaN to an int")
            return int(v)  # truncates toward zero, like C++
        return int(v)
    if typ in FLOAT_TYPES:
        if isinstance(v, (Vec, Mat, Array)):
            raise CppError(f"can't store a {v!r} in a {typ}")
        return float(v)
    if typ == "bool":
        return truth(v)
    if typ in VEC_SIZES and not isinstance(v, Vec):
        return Vec([v] * VEC_SIZES[typ])
    return v


def binop(op, a, b):
    if isinstance(a, Elem):
        a = float(a)
    if isinstance(b, Elem):
        b = float(b)
    if isinstance(a, (Vec, Mat)) or isinstance(b, (Vec, Mat)):
        return vec_op(op, a, b)
    if isinstance(a, str) or isinstance(b, str):
        if op in ("==", "!="):
            return (a == b) if op == "==" else (a != b)
        raise CppError("arithmetic on a string")
    if isinstance(a, bool):
        a = int(a)
    if isinstance(b, bool):
        b = int(b)
    both_int = isinstance(a, int) and isinstance(b, int)
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        if b == 0:
            raise CppError("division by zero")
        if both_int:
            q = abs(a) // abs(b)
            return q if (a >= 0) == (b >= 0) else -q
        return a / b
    if op == "%":
        if not both_int:
            raise CppError("% needs whole numbers in C++ (use fmod for floats)")
        if b == 0:
            raise CppError("% by zero")
        return int(math.fmod(a, b))
    if op == "<":
        return a < b
    if op == ">":
        return a > b
    if op == "<=":
        return a <= b
    if op == ">=":
        return a >= b
    if op == "==":
        return a == b
    if op == "!=":
        return a != b
    if both_int:
        return {"&": a & b, "|": a | b, "^": a ^ b, "<<": a << b, ">>": a >> b}[op]
    raise CppError(f"{op} needs whole numbers")


def vec_op(op, a, b):
    if isinstance(a, Mat) or isinstance(b, Mat):
        if op == "*" and isinstance(a, Mat) and isinstance(b, Mat):
            n = len(a.cols)
            return Mat([[sum(a.cols[k][r] * b.cols[c][k] for k in range(n)) for r in range(n)] for c in range(n)])
        if op == "*" and isinstance(a, Mat) and isinstance(b, Vec):
            n = len(a.cols)
            if len(b.c) != n:
                raise CppError(f"a mat{n} times a vec{len(b.c)}")
            return Vec([sum(a.cols[k][r] * b.c[k] for k in range(n)) for r in range(n)])
        if op in ("*", "/") and isinstance(a, Mat) and isinstance(b, (int, float)):
            return Mat([[x * b if op == "*" else x / b for x in col] for col in a.cols])
        if op == "*" and isinstance(b, Mat) and isinstance(a, (int, float)):
            return Mat([[x * a for x in col] for col in b.cols])
        if op in ("==", "!="):
            same = isinstance(a, Mat) and isinstance(b, Mat) and a.cols == b.cols
            return same if op == "==" else not same
        raise CppError(f"can't do {op} with a matrix there")
    if op in ("==", "!="):
        same = isinstance(a, Vec) and isinstance(b, Vec) and a.c == b.c
        return same if op == "==" else not same
    if op not in "+-*/":
        raise CppError(f"can't do {op} with vectors")
    xs = a.c if isinstance(a, Vec) else None
    ys = b.c if isinstance(b, Vec) else None
    if xs is not None and ys is not None and len(xs) != len(ys):
        raise CppError(f"vec{len(xs)} {op} vec{len(ys)}: the sizes differ")
    n = len(xs if xs is not None else ys)
    xs = xs if xs is not None else [float(a)] * n
    ys = ys if ys is not None else [float(b)] * n
    f = {"+": lambda x, y: x + y, "-": lambda x, y: x - y, "*": lambda x, y: x * y,
         "/": lambda x, y: x / y if y else _div0()}[op]
    return Vec([f(x, y) for x, y in zip(xs, ys)])


def _div0():
    raise CppError("division by zero")


CONSTANTS = {"M_PI": math.pi, "pi": math.pi, "two_pi": 2 * math.pi, "half_pi": math.pi / 2, "PI": math.pi,
             "GL_FALSE": 0, "GL_TRUE": 1}


def call_builtin(interp, name, args):
    if name.startswith("gl") and name[2:3].isupper():
        return interp.gl(name, args)
    if name in VEC_SIZES:
        n = VEC_SIZES[name]
        flat = []
        for a in args:
            flat += a.c if isinstance(a, Vec) else [a]
        if len(flat) == 1:
            flat = flat * n
        if not flat:
            flat = [0] * n
        if len(flat) < n:
            raise CppError(f"{name} needs {n} numbers, got {len(flat)}")
        return Vec(flat[:n])
    if name in ("mat4", "mat3", "mat2"):
        n = int(name[3])
        if not args:
            return Mat.identity(n)
        if len(args) == 1 and isinstance(args[0], Mat):
            m = args[0]
            return Mat([[m.cols[c][r] if c < len(m.cols) and r < len(m.cols) else float(r == c) for r in range(n)]
                        for c in range(n)])
        if len(args) == 1:
            return Mat.identity(n, float(args[0]))
        flat = []
        for a in args:
            flat += a.c if isinstance(a, Vec) else [a]
        return Mat([flat[c * n:(c + 1) * n] for c in range(n)])
    if name in INT_TYPES or name in FLOAT_TYPES or name == "bool":  # float(x), int(x)
        return convert(args[0], name)
    if name == "translate":
        m, v = args
        out = m.copy()
        out.cols[3] = [m.cols[0][r] * v.c[0] + m.cols[1][r] * v.c[1] + m.cols[2][r] * v.c[2] + m.cols[3][r]
                       for r in range(4)]
        return out
    if name == "scale":
        m, v = args
        out = m.copy()
        for i in range(3):
            out.cols[i] = [x * v.c[i] for x in m.cols[i]]
        return out
    if name == "rotate":
        m, angle, axis = args
        c, s = math.cos(angle), math.sin(angle)
        length = math.sqrt(sum(x * x for x in axis.c))
        if not length:
            raise CppError("rotating around a zero-length axis")
        x, y, z = (k / length for k in axis.c)
        t = [(1 - c) * x, (1 - c) * y, (1 - c) * z]
        r = [[c + t[0] * x, t[0] * y + s * z, t[0] * z - s * y],
             [t[1] * x - s * z, c + t[1] * y, t[1] * z + s * x],
             [t[2] * x + s * y, t[2] * y - s * x, c + t[2] * z]]
        out = m.copy()
        for i in range(3):
            out.cols[i] = [m.cols[0][k] * r[i][0] + m.cols[1][k] * r[i][1] + m.cols[2][k] * r[i][2] for k in range(4)]
        return out
    if name == "value_ptr":
        return args[0]
    if name == "radians":
        return binop("*", args[0], math.pi / 180)
    if name == "degrees":
        return binop("*", args[0], 180 / math.pi)
    if name in ("sin", "cos", "tan", "sqrt", "floor", "ceil", "asin", "acos", "atan", "exp", "log", "sinf", "cosf",
                "sqrtf", "floorf", "round", "trunc", "fabs", "fabsf"):
        fn = {"fabs": abs, "fabsf": abs, "round": lambda x: float(math.floor(x + 0.5)) if x >= 0 else -float(
            math.floor(-x + 0.5)), "trunc": lambda x: float(math.trunc(x))}.get(name) or getattr(math, name.rstrip("f"))
        if isinstance(args[0], Vec):
            return Vec([fn(x) for x in args[0].c])
        try:
            return float(fn(args[0]))
        except ValueError:
            raise CppError(f"{name}({fmt(args[0])}) is undefined")
    if name == "atan2":
        return math.atan2(args[0], args[1])
    if name in ("pow", "powf"):
        return float(args[0]) ** float(args[1])
    if name == "fmod":
        return math.fmod(args[0], args[1])
    if name == "abs":
        return abs(args[0]) if not isinstance(args[0], Vec) else Vec([abs(x) for x in args[0].c])
    if name in ("min", "max"):
        a, b = args
        if isinstance(a, Vec):
            return Vec([(min if name == "min" else max)(x, y) for x, y in zip(a.c, b.c)])
        return (min if name == "min" else max)(a, b)
    if name == "clamp":
        x, lo, hi = args
        return max(lo, min(hi, x))
    if name == "mix":
        a, b, t = args
        return binop("+", a, binop("*", binop("-", b, a), t))
    if name == "dot":
        return sum(x * y for x, y in zip(args[0].c, args[1].c))
    if name == "cross":
        a, b = args[0].c, args[1].c
        return Vec([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])
    if name == "length":
        return math.sqrt(sum(x * x for x in args[0].c))
    if name == "normalize":
        n = math.sqrt(sum(x * x for x in args[0].c))
        if not n:
            raise CppError("normalizing a zero-length vector")
        return Vec([x / n for x in args[0].c])
    if name in ("pi", "two_pi", "half_pi"):
        return CONSTANTS[name]
    if name == "size":
        return len(args[0].items)
    raise CppError(f"I don't know the function {name}()")


# ---------- entry points ----------

def run(code, env=None):
    """Run statements (no main() needed). Returns the Interp (vars in interp.scopes[0])."""
    interp = Interp(env)
    statements = Parser(tokenize(code)).program()
    try:
        interp.run(statements)
    except (Break, Continue):
        raise CppError("break/continue outside a loop")
    except Return:
        pass
    except RecursionError:
        raise CppError("the code is nested too deeply")
    return interp


def evaluate(expr, env=None):
    p = Parser(tokenize(expr))
    e = p.expression()
    if p.peek()[0] != "end":
        raise CppError(f"unexpected '{p.peek()[1]}' after the expression")
    return Interp(env).eval(e)


def numbers(text, env=None):
    """The numbers in a C++ answer that lists them: '{0.0f, 1.0f / 16, 0.5f}', a whole declaration
    ('float vertices[] = {...};'), or bare values separated by commas or lines. Each one is evaluated as C++
    (so 3 / 16 is 0). Returns a list of numbers."""
    code = strip_comments(text)
    if "{" not in code and re.search(r"[A-Za-z_]\w*\s*=(?!=)", code):
        # assignments like "float u0 = 1.0f / 4, v0 = 0.5f;" or "u0 = 0.25": the values, in order
        try:
            interp = Interp(env)
            interp.run(Parser(tokenize(code if code.rstrip().endswith(";") else code + ";")).program())
            values = [v for k, v in interp.scopes[0].items() if not env or k not in env]
            if values and all(isinstance(v, (int, float)) for v in values):
                return values
        except CppError:
            pass
        code = re.sub(r"\b(const|constexpr|float|double|int|auto|GLfloat)\b", " ", code)
        code = re.sub(r"\b[A-Za-z_]\w*\s*=(?!=)", " ", code)
    if "{" in code:
        parts = re.findall(r"\{([^{}]*)\}", code)
        code = ",".join(parts)
    code = code.replace(";", ",")
    out = []
    for piece in re.split(r",|\n", code):
        piece = piece.strip()
        if not piece:
            continue
        try:
            v = evaluate(piece, env)
        except CppError:
            words = piece.split()
            if len(words) > 1:
                out += [evaluate(w, env) for w in words]
                continue
            raise
        if isinstance(v, Vec):
            out += v.c
        elif isinstance(v, (int, float)):
            out.append(v)
        else:
            raise CppError(f"{piece!r} isn't a number")
    return out
