"""C++ mode: find the bug, write a few lines (checked for the key pieces), what does this print, and general knowledge.

The expected outputs below were checked by compiling and running each snippet (tools/check_cpp.py)."""
import random

import cpp_oop
from cpp_algorithms import ALGO_OUTPUTS, algorithm_question
from coding import bug_question, pattern_code_question, pick, same_output
from rich import code_block
from question import CORRECT, INCORRECT, RETRY, Question, ask_in_terminal

# ---------- find the bug ----------

BUGS = [
    ('''
int& biggest(std::vector<int> v) {
    int best = v[0];
    for (int x : v) best = std::max(best, x);
    return best;  @@
}
''', "Returns a reference to the local variable best, which is destroyed when the function returns (dangling reference). "
     "Return by value: int biggest(...).", "What happens to locals when the function returns?"),

    ('''
std::vector<int> v = {1, 2, 3};
int sum = 0;
for (int i = 0; i <= v.size(); ++i) {  @@
    sum += v[i];
}
''', "i <= v.size() reads v[3], one past the end (undefined behavior). Use i < v.size(), or a range-for.",
     "What's the last index used?"),

    ('''
int* arr = new int[10];
// ... use arr ...
delete arr;  @@
''', "Memory from new[] must be freed with delete[] arr. Better: std::vector<int> arr(10) and no manual delete.",
     "new[] pairs with which delete?"),

    ('''
struct Base {
    ~Base() { }  @@
};
struct Derived : Base {
    std::vector<int> data;
};
Base* p = new Derived();
delete p;
''', "Deleting a Derived through a Base* needs a virtual destructor; otherwise Derived's destructor never runs "
     "(undefined behavior, leaks data). Write virtual ~Base() = default;", "What runs when you delete through a base pointer?"),

    ('''
std::vector<int> v = {1, 2, 2, 3};
for (auto it = v.begin(); it != v.end(); ++it) {
    if (*it == 2) v.erase(it);  @@
}
''', "erase invalidates it, and the loop then increments an invalid iterator. Use it = v.erase(it) without ++it in that case, "
     "or the erase-remove idiom / std::erase(v, 2) (C++20).", "Is `it` still valid after erase?"),

    ('''
int total;  @@
for (int x : values) {
    total += x;
}
''', "total is never initialized, so it starts with garbage (reading it is undefined behavior). int total = 0;",
     "What's total's starting value?"),

    ('''
int sum = 7, count = 2;
double avg = sum / count;  @@
std::cout << avg;   // prints 3, not 3.5
''', "sum / count is integer division (3) before it's converted to double. "
     "Use static_cast<double>(sum) / count.", "What type is sum / count?"),

    ('''
int x = get_value();
if (x = 5) {  @@
    std::cout << "five";
}
''', "x = 5 assigns (and is always true). Use ==. (Compilers warn about this; turn on -Wall.)",
     "Assignment or comparison?"),

    ('''
int* p = new int(42);
delete p;
std::cout << *p;  @@
''', "Use after free: p still points at the freed memory (dangling pointer). Don't use p after delete "
     "(set it to nullptr), or use std::unique_ptr.", "Is the memory still yours?"),

    ('''
struct Animal { virtual std::string name() const { return "animal"; } };
struct Dog : Animal { std::string name() const override { return "dog"; } };

void print(Animal a) { std::cout << a.name(); }  @@

Dog d;
print(d);   // prints "animal"
''', "Passing by value slices the Dog down to a plain Animal, so virtual dispatch is lost. "
     "Take it by reference: void print(const Animal& a).", "What's copied when you pass by value?"),

    ('''
switch (level) {
    case 1:
        std::cout << "low";  @@
    case 2:
        std::cout << "high";
        break;
}
''', "Missing break: case 1 falls through and also prints \"high\". Add break; (or [[fallthrough]]; if intended).",
     "What happens after case 1's statement?"),

    ('''
std::vector<int> v = {1, 2, 3};
for (size_t i = v.size() - 1; i >= 0; --i) {  @@
    std::cout << v[i];
}
''', "size_t is unsigned, so i >= 0 is always true; after 0 it wraps to a huge number. "
     "Use for (size_t i = v.size(); i-- > 0;) or a reverse iterator.", "Can an unsigned number be negative?"),

    ('''
std::unique_ptr<int> a = std::make_unique<int>(5);
std::unique_ptr<int> b = a;  @@
''', "unique_ptr can't be copied (it's the sole owner). Transfer ownership: auto b = std::move(a); (then a is null).",
     "How many owners can a unique_ptr have?"),

    ('''
char* s = "hello";  @@
s[0] = 'H';
''', "String literals are read-only (const char[]); writing to one is undefined behavior, and modern C++ won't even "
     "convert it to char*. Use std::string s = \"hello\"; or char s[] = \"hello\";", "Where do string literals live?"),

    ('''
int sign(int x) {
    if (x > 0) return 1;
    if (x < 0) return -1;
}  @@
''', "When x == 0 the function falls off the end without returning: undefined behavior for a non-void function. Add return 0;",
     "What does sign(0) return?"),

    ('''
std::vector<int> v = {1, 2, 3};
for (auto x : v) {  @@
    x *= 2;
}
// v is still {1, 2, 3}
''', "auto x is a copy of each element, so doubling it doesn't touch v. Use auto& x.", "Copy or reference?"),

    ('''
class Point {
    int x;
public:
    Point(int x) { x = x; }  @@
};
''', "The parameter x shadows the member, so x = x assigns the parameter to itself and the member stays uninitialized. "
     "Use a member initializer list: Point(int x) : x(x) {} (or this->x = x).", "Which x is which?"),

    ('''
void fill(int arr[]) {
    for (int i = 0; i < sizeof(arr) / sizeof(arr[0]); ++i)  @@
        arr[i] = 0;
}
''', "An array parameter is really a pointer, so sizeof(arr) is the pointer size (8), not the array size. "
     "Pass the length, or use std::array / std::vector / std::span.", "What is sizeof of a pointer?"),

    ('''
std::string_view name() {
    std::string s = "temporary";
    return s;  @@
}
''', "string_view doesn't own its characters; s is destroyed at the end of the function, so the view dangles. "
     "Return std::string.", "Who owns the characters?"),

    ('''
std::vector<int> v = {1, 2, 3};
int& first = v[0];
v.push_back(4);  @@
std::cout << first;
''', "push_back may reallocate the vector's storage, which invalidates first (it now refers to freed memory). "
     "Take the reference after the push_back, or use an index.", "What can push_back do to existing elements' addresses?"),

    ('''
#include <iostream>
int main() {
    int a = 2147483647;
    int b = a + 1;  @@
    std::cout << b;
}
''', "Signed integer overflow is undefined behavior (it doesn't reliably wrap). Use a wider type (long long) "
     "or check before adding.", "What's the largest int?"),
]


def bug():
    code, why, hint = random.choice(BUGS)
    return bug_question(code, why, hint, lang="cpp")


# ---------- write code (checked for the key pieces) ----------

W = []


def write(task, requirements, model, why="", hint=None, forbid=()):
    W.append(lambda: pattern_code_question(task, requirements, model, why, hint, cpp=True, forbid=forbid))


write("Make `p` a pointer to the `int x`.",
      [(r"int \* p = & x", "int* p = &x")], "int* p = &x;", "& takes the address; * in a declaration makes a pointer type.")
write("Make `r` a reference to the `int x`.",
      [(r"int & r = x\b", "int& r = x")], "int& r = x;", "A reference is another name for x; it must be initialized and can't be re-seated.")
write("`p` is an `int*` pointing at `x`. Use `p` to set `x` to 10.",
      [(r"\* p = 10", "*p = 10")], "*p = 10;", "*p dereferences the pointer: it IS x.",
      forbid=[(r"(^|[^*])\bp = 10", "p = 10 changes the pointer itself, not x")])
write("Make `v` a vector of 5 `int`s, all 0.",
      [([r"std::vector < int > v \( 5 \)", r"std::vector < int > v \( 5 , 0 \)", r"std::vector < int > v \{ 0 , 0 , 0 , 0 , 0 \}",
         r"std::vector < int > v = \{ 0 , 0 , 0 , 0 , 0 \}", r"std::vector < int > v = std::vector < int > \( 5"],
        "std::vector<int> v(5)")],
      "std::vector<int> v(5);   // or v(5, 0)",
      "Careful: std::vector<int> v{5} is ONE element with value 5 (braces mean a list of elements).",
      forbid=[(r"v \{ 5 \}", "v{5} makes one element (5), not five zeros")])
write("Double every element of `std::vector<int> v` in place with a range-for loop.",
      [(r"for \( (auto|int) & \w+ : v \)", "a range-for by reference: for (auto& x : v)"), (r"\*= 2|= \w+ \* 2|= 2 \* \w+|\+= \w+", "doubling")],
      "for (auto& x : v) x *= 2;", "Without &, x is a copy and v doesn't change.")
write("Make a `std::unique_ptr` owning a new `Widget` (default constructed).",
      [([r"std::make_unique < Widget > \( \)", r"std::unique_ptr < Widget > \w+ \( new Widget"], "std::make_unique<Widget>()")],
      "auto w = std::make_unique<Widget>();", "make_unique avoids a raw new and is exception safe.")
write("Write a lambda `sq` that squares an `int`, and call it on 7.",
      [(r"\[ \] \( (int|auto) \w+ \)", "a lambda [](int x)"), (r"return \w+ \* \w+", "returning x * x"), (r"sq \( 7 \)", "calling sq(7)")],
      "auto sq = [](int x) { return x * x; };\nint y = sq(7);")
write("Sort `std::vector<int> v` in descending order.",
      [(r"std::sort \(", "std::sort(...)"),
       ([r"std::greater", r"\[ \] \( (int|auto|const int &|const auto &) \w+ , (int|auto|const int &|const auto &) \w+ \) \{ return \w+ > \w+",
         r"v\.rbegin \( \) , v\.rend \( \)"], "a descending comparison (std::greater<int>() or a > lambda)")],
      "std::sort(v.begin(), v.end(), std::greater<int>());\n// or: std::sort(v.rbegin(), v.rend());")
write("Declare a function `total` that takes a `std::vector<int>` without copying it, and can't modify it, returning an `int`.",
      [(r"int total \( const std::vector < int > &", "int total(const std::vector<int>& v)")],
      "int total(const std::vector<int>& v);", "const & = no copy, no modification. The usual way to pass big objects.")
write("Move the `std::string a` into a new string `b` (without copying the characters).",
      [(r"std::string b = std::move \( a \)|std::string b \( std::move \( a \) \)|std::string b \{ std::move \( a \) \}|auto b = std::move \( a \)",
        "std::string b = std::move(a)")],
      "std::string b = std::move(a);", "std::move just casts a to an rvalue so the move constructor is chosen; a is left valid but unspecified (usually empty).")
write("Loop over `std::map<std::string, int> m` and print each key and value, using structured bindings.",
      [(r"for \( (const )?auto & ?\[ \w+ , \w+ \] : m \)", "for (const auto& [key, value] : m)"), (r"std::cout", "printing with std::cout")],
      'for (const auto& [key, value] : m)\n    std::cout << key << " " << value << "\\n";')
write("Declare `p`: a pointer that can't be re-pointed, to an `int x` that can't be changed through it.",
      [([r"const int \* const p = & x", r"int const \* const p = & x"], "const int* const p = &x")],
      "const int* const p = &x;", "Read right to left: p is a const pointer to an int that's const.")
write("Check whether the value 3 is in `std::vector<int> v` (set `bool found`).",
      [([r"std::find \( v\.begin \( \) , v\.end \( \) , 3 \) != v\.end \( \)", r"std::ranges::find \( v , 3 \) != v\.end \( \)",
         r"std::count \( v\.begin \( \) , v\.end \( \) , 3 \)", r"std::ranges::contains \( v , 3 \)", r"std::any_of"],
        "std::find(v.begin(), v.end(), 3) != v.end()"), (r"bool found|auto found", "bool found = ...")],
      "bool found = std::find(v.begin(), v.end(), 3) != v.end();")
write("Allocate an array of `n` `int`s on the heap, then free it (raw `new`/`delete`).",
      [(r"new int \[ n \]", "new int[n]"), (r"delete \[ \] \w+", "delete[] (with brackets)")],
      "int* a = new int[n];\n// ...\ndelete[] a;", "In real code prefer std::vector<int> a(n).")
write("Write a function template `mx(a, b)` that returns the larger of two values of the same type `T`.",
      [(r"template < (typename|class) T >", "template <typename T>"), (r"T mx \( T \w+ , T \w+ \)|T mx \( const T & \w+ , const T & \w+ \)|auto mx \(", "T mx(T a, T b)"),
       (r"return", "a return")],
      "template <typename T>\nT mx(T a, T b) { return a > b ? a : b; }")
write("Swap the values of `int`s `a` and `b` using the standard library.",
      [(r"std::swap \( a , b \)", "std::swap(a, b)")], "std::swap(a, b);")
write("Make a `std::shared_ptr` `p` to an `int` holding 5, and a second `shared_ptr` `q` that shares ownership.",
      [(r"std::make_shared < int > \( 5 \)", "std::make_shared<int>(5)"), (r"= \w+ ;|\( \w+ \) ;", "copying it into a second shared_ptr")],
      "auto p = std::make_shared<int>(5);\nauto q = p;   // use_count() is now 2")
write("Read a whole line of text from `std::cin` into the `std::string line`.",
      [(r"std::getline \( std::cin , line \)", "std::getline(std::cin, line)")], "std::getline(std::cin, line);",
      "std::cin >> line stops at the first space.")
write("Declare a class `Counter` with a private `int count`, and a public const member function `get()` that returns it.",
      [(r"class Counter", "class Counter"), (r"int count", "an int count member"), (r"public :", "a public: section"),
       (r"int get \( \) const", "int get() const")],
      "class Counter {\n    int count = 0;\npublic:\n    int get() const { return count; }\n};",
      "Class members are private by default; const after the parameter list promises get() won't modify the object.")

write("Sort std::vector<int> v in ascending order in place.",
      [([r"std::sort \( v\.begin \(\) , v\.end \(\) \)", r"std::ranges::sort \( v \)"],
        "sort v from smallest to largest")],
      "std::sort(v.begin(), v.end());")
write("Given std::vector<int> v, build counts so each integer maps to its frequency.",
      [([r"std::map < int , int > counts", r"std::unordered_map < int , int > counts"],
        "an integer-to-frequency map named counts"),
       ([r"for \( (int|auto|const int) x : v \)", r"for \( (int|auto|const int) &?x : v \)"],
        "a range-for over v"),
       ([r"\+\+ counts \[ x \]", r"counts \[ x \] \+\+", r"counts \[ x \] \+= 1",
         r"counts \[ x \] = counts \[ x \] \+ 1"], "increment counts[x]")],
      "std::map<int, int> counts;\nfor (int x : v) ++counts[x];",
      "The first time a key is used, map operator[] creates its value as 0.")
write("Given std::vector<int> v, set duplicate_count to the number of extra occurrences beyond each value's first.",
      [(r"int duplicate_count = 0", "start duplicate_count at 0"),
       ([r"std::unordered_set < int > seen", r"std::set < int > seen"],
        "a set of values already seen"),
       ([r"for \( (int|auto|const int) x : v \)", r"for \( (int|auto|const int) &?x : v \)"],
        "a range-for over v"),
       (r"seen\.insert \( x \)", "insert each x into seen"),
       (r"\.second", "check whether insertion succeeded"),
       ([r"\+\+ duplicate_count", r"duplicate_count \+\+", r"duplicate_count \+= 1"],
        "increment duplicate_count when x was already present")],
      "std::unordered_set<int> seen;\nint duplicate_count = 0;\nfor (int x : v)\n    if (!seen.insert(x).second) ++duplicate_count;",
      "insert(...).second is false when the value was already in the set.")
write("Rotate std::vector<int> v to the right by non-negative k positions in place; v may be empty.",
      [(r"std::rotate \(", "use std::rotate"),
       ([r"if \( !v\.empty \(\) \)", r"if \( v\.size \( \) > 0 \)"], "guard the empty vector"),
       (r"k %=? v\.size \( \)", "reduce k modulo v.size()"),
       (r"v\.end \( \) -", "start the rotation at the end minus the shift")],
      "if (!v.empty()) {\n    k %= v.size();\n    std::rotate(v.begin(), v.end() - k, v.end());\n}",
      "std::rotate moves the middle point to the front; use k modulo the vector length.")
write("Given std::vector<int> v, build unique with each value once, keeping its first-occurrence order.",
      [(r"std::vector < int > unique", "create an output vector named unique"),
       ([r"std::unordered_set < int > seen", r"std::set < int > seen"],
        "track values already copied"),
       ([r"for \( (int|auto|const int) x : v \)", r"for \( (int|auto|const int) &?x : v \)"],
        "visit v from left to right"),
       (r"seen\.insert \( x \)", "insert x into the set"),
       (r"\.second", "append only when insertion succeeds"),
       (r"unique\.push_back \( x \)", "append each first occurrence to unique")],
      "std::vector<int> unique;\nstd::unordered_set<int> seen;\nfor (int x : v)\n    if (seen.insert(x).second) unique.push_back(x);",
      "A set detects repeats, while the output vector preserves the input order.")

WRITE = W


# ---------- what does this print? ----------
# (code, expected output, why). Statements are wrapped in main() when checked; snippets with their own main() aren't.

OUTPUTS = [
    ("int x = 10;\nint& r = x;\nr = 20;\nstd::cout << x;", "20", "r is another name for x."),
    ("int a = 1, b = 2;\nint& r = a;\nr = b;\nb = 3;\nstd::cout << a;", "2",
     "r = b copies b's value into a; a reference can't be re-seated to b."),
    ("int x = 5;\nint* p = &x;\n*p += 1;\np = nullptr;\nstd::cout << x;", "6", "Changing p itself doesn't affect x."),
    ("std::cout << 7 / 2 << \" \" << -7 / 2 << \" \" << 7 % -3 << \" \" << -7 % 3;", "3 -3 1 -1",
     "Integer division truncates toward zero, and % takes the sign of the left operand (unlike Python)."),
    ("std::cout << 5u - 6;", "4294967295", "Unsigned arithmetic wraps around modulo 2^32 (for 32-bit unsigned)."),
    ("std::vector<int> a{3, 5};\nstd::vector<int> b(3, 5);\nstd::cout << a.size() << \" \" << b.size();", "2 3",
     "Braces = a list of elements {3, 5}; parentheses = (count, value)."),
    ("char c = 'A' + 2;\nstd::cout << c;", "C", "chars are small integers; 'A' + 2 is 'C'."),
    ("std::cout << sizeof(char) << \" \" << sizeof(int32_t) << \" \" << sizeof(double);", "1 4 8",
     "sizeof(char) is 1 by definition; int32_t is exactly 4 bytes; double is 8 on every common platform."),
    ("int arr[5] = {1, 2};\nstd::cout << sizeof(arr) / sizeof(arr[0]) << \" \" << arr[4];", "5 0",
     "The array has 5 ints; elements without an initializer are zeroed."),
    ("void f(int x) { x = 5; }\nvoid g(int& x) { x = 5; }\nint main() {\n    int a = 1, b = 1;\n    f(a);\n    g(b);\n    std::cout << a << b;\n}",
     "15", "f gets a copy; g gets a reference to b."),
    ("int counter() {\n    static int n = 0;\n    return ++n;\n}\nint main() {\n    counter();\n    counter();\n    std::cout << counter();\n}",
     "3", "A static local is initialized once and keeps its value between calls."),
    ("std::string s = \"abc\";\ns += 'd';\ns.insert(0, \"x\");\nstd::cout << s << \" \" << s.size();", "xabcd 5", "+= appends, insert(pos, str) inserts."),
    ("int i = 5;\nint j = i++;\nint k = ++i;\nstd::cout << i << j << k;", "757", "i++ returns the old value; ++i increments first and returns the new one."),
    ("std::vector<int> v = {4, 1, 3};\nstd::sort(v.begin(), v.end());\nfor (int x : v) std::cout << x;", "134", "std::sort sorts ascending by default."),
    ("std::map<std::string, int> m;\nm[\"b\"] = 2;\nm[\"a\"] = 1;\nstd::cout << m.size() << m[\"c\"] << m.size();", "203",
     "Reading m[\"c\"] with [] inserts a default value (0). Use find() or contains() to look without inserting."),
    ("std::map<int, char> m = {{3, 'c'}, {1, 'a'}, {2, 'b'}};\nfor (auto& [k, v] : m) std::cout << v;", "abc", "std::map keeps keys sorted."),
    ("auto p = std::make_shared<int>(1);\nauto q = p;\n{\n    auto r = p;\n    std::cout << p.use_count();\n}\nstd::cout << p.use_count();",
     "32", "Each copy of a shared_ptr adds an owner; r's scope ending removes one."),
    ("std::unique_ptr<int> a = std::make_unique<int>(7);\nstd::unique_ptr<int> b = std::move(a);\nstd::cout << (a == nullptr) << *b;",
     "17", "Moving a unique_ptr transfers ownership and leaves the source null (bools print as 1/0)."),
    ("struct A { virtual void hi() { std::cout << \"A\"; } };\nstruct B : A { void hi() override { std::cout << \"B\"; } };\n"
     "int main() {\n    B b;\n    A& ref = b;\n    A copy = b;\n    ref.hi();\n    copy.hi();\n}", "BA",
     "Through a reference, the virtual call picks B's version; the copy was sliced into a plain A."),
    ("struct A { void hi() { std::cout << \"A\"; } };\nstruct B : A { void hi() { std::cout << \"B\"; } };\n"
     "int main() {\n    B b;\n    A* p = &b;\n    p->hi();\n    b.hi();\n}", "AB",
     "Without virtual, the call is decided by the pointer's static type (A*)."),
    ("int x = 3;\nauto add = [x](int y) { return x + y; };\nx = 100;\nstd::cout << add(1);", "4",
     "[x] captures a copy of x when the lambda is created."),
    ("int x = 3;\nauto add = [&x](int y) { return x + y; };\nx = 100;\nstd::cout << add(1);", "101", "[&x] captures by reference, so it sees later changes."),
    ("std::vector<int> v;\nv.reserve(10);\nstd::cout << v.size() << \" \" << (v.capacity() >= 10);", "0 1",
     "reserve allocates capacity but adds no elements; size stays 0."),
    ("int a[] = {10, 20, 30};\nint* p = a;\nstd::cout << *(p + 2) << \" \" << p[1];", "30 20", "p + 2 moves two ints along; p[1] is *(p + 1)."),
    ("std::string s = \"hello\";\nstd::cout << s.substr(1, 3) << \" \" << s.find('l') << \" \" << s.back();", "ell 2 o",
     "substr(pos, count); find returns the first index; back() is the last char."),
    ("double d = 3.99;\nint i = d;\nint j = static_cast<int>(-d);\nstd::cout << i << \" \" << j;", "3 -3", "Converting to int truncates toward zero."),
    ("bool b = 5;\nint n = true + true;\nstd::cout << b << \" \" << n;", "1 2", "Any nonzero value converts to true (1)."),
    ("int x = 0;\nif (x = 0) std::cout << \"yes\";\nelse std::cout << \"no\";", "no", "x = 0 assigns 0, and 0 is false."),
    ("const char* s = \"abc\";\nstd::cout << *s << s[2] << *(s + 1);", "acb", "*s is the first char; s[2] the third; *(s + 1) the second."),
    ("std::vector<int> v = {1, 2, 3, 4};\nv.erase(v.begin() + 1);\nv.push_back(9);\nfor (int x : v) std::cout << x;", "1349",
     "erase removes the element at the iterator and shifts the rest down."),
]


def output_question():
    code, expected, why = random.choice(OUTPUTS + ALGO_OUTPUTS)
    prompt = f"What does this print?\n\n{code_block(code, 'cpp')}\n\n= ?: "

    def grade(response):
        if not response.strip():
            return RETRY, "Type what it prints."
        if same_output(response, expected) or same_output(response.replace(" ", ""), expected.replace(" ", "")):
            return CORRECT, f"Correct! {why}"
        return INCORRECT, f"Incorrect ({expected}). {why}"

    return Question(prompt, grade)


# ---------- concepts: write code that uses the idea (checked for the key pieces) ----------

def cw(task, requirements, model, why="", hint=None, forbid=()):
    return lambda: pattern_code_question(task, requirements, model, why, hint, cpp=True, forbid=forbid)


KNOWLEDGE = [
    cw("Write `void reset(int& x)` that sets the caller's variable to 0.",
       [(r"void reset \( int & \w+ \)", "void reset(int& x)"), (r"\b\w+ = 0", "assigning 0 through the reference")],
       "void reset(int& x) { x = 0; }",
       "A reference parameter is another name for the caller's variable; a plain int parameter would be a copy."),
    cw("Write `void reset_ptr(int* p)` that sets the int `p` points at to 0, but only if `p` isn't null.",
       [(r"void reset_ptr \( int \* p \)", "void reset_ptr(int* p)"),
        ([r"if \( p \)", r"if \( p != nullptr \)", r"if \( nullptr != p \)", r"if \( p != NULL \)", r"if \( !p \) return"], "a null check: if (p)"),
        (r"\* p = 0", "*p = 0")],
       "void reset_ptr(int* p) {\n    if (p != nullptr) *p = 0;\n}",
       "Unlike a reference, a pointer can be null, so check before dereferencing. Use nullptr (not NULL or 0) for 'no object'."),
    cw("Write an RAII class `File`: its constructor takes a `std::FILE* f` and stores it; its destructor calls "
       "`std::fclose` on it (if it isn't null).",
       [(r"(class|struct) File", "class File"), (r"File \( std::FILE \* \w+ \)", "a constructor File(std::FILE* f)"),
        (r"~File \( \)", "a destructor ~File()"), (r"std::fclose \(", "std::fclose(...) in the destructor")],
       "class File {\n    std::FILE* f;\npublic:\n    explicit File(std::FILE* f) : f(f) {}\n    ~File() { if (f) std::fclose(f); }\n};",
       "RAII: the constructor acquires, the destructor releases. The destructor runs on every exit from the scope, "
       "including exceptions, so the file can't leak."),
    cw("Inside `struct Circle { double r; ... };`, add a member function `area()` returning `3.14159 * r * r` that can be "
       "called on a `const Circle`.",
       [(r"double area \( \) const", "double area() const"), (r"r \* r", "r * r")],
       "struct Circle {\n    double r;\n    double area() const { return 3.14159 * r * r; }\n};",
       "const after the parameter list promises not to modify the object, so the function is allowed on const objects."),
    cw("Write `struct Shape` with a `virtual double area() const` returning 0 and a virtual destructor, and "
       "`struct Square : Shape` with a `double side` member that overrides `area` (mark it `override`).",
       [(r"virtual double area \( \) const", "virtual double area() const in Shape"), (r"virtual ~Shape \( \)", "virtual ~Shape()"),
        (r"struct Square : (public )?Shape", "struct Square : Shape"), (r"double side", "double side"),
        (r"double area \( \) const override", "double area() const override")],
       "struct Shape {\n    virtual double area() const { return 0; }\n    virtual ~Shape() = default;\n};\n"
       "struct Square : Shape {\n    double side = 0;\n    double area() const override { return side * side; }\n};",
       "virtual makes calls through a Shape& or Shape* run the derived version; override makes the compiler check that "
       "you really override something."),
    cw("Write the move constructor of `struct Buffer { std::vector<int> data; };`: it steals `other.data` instead of "
       "copying it, and is `noexcept`.",
       [(r"Buffer \( Buffer && \w+ \) noexcept", "Buffer(Buffer&& other) noexcept"), (r"std::move \( \w+\.data \)", "std::move(other.data)")],
       "struct Buffer {\n    std::vector<int> data;\n    Buffer(Buffer&& other) noexcept : data(std::move(other.data)) {}\n};",
       "std::move only casts to an rvalue; it's the vector's move constructor that steals the buffer. noexcept lets "
       "std::vector move (not copy) Buffers when it grows."),
    cw("Transfer ownership of `std::unique_ptr<int> a` into a new `std::unique_ptr<int> b`.",
       [([r"(auto|std::unique_ptr < int >) b = std::move \( a \)", r"std::unique_ptr < int > b \( std::move \( a \) \)",
          r"std::unique_ptr < int > b \{ std::move \( a \) \}"], "b = std::move(a)")],
       "std::unique_ptr<int> b = std::move(a);   // a is now nullptr",
       "A unique_ptr has exactly one owner, so it can't be copied, only moved. (A shared_ptr can be copied: it counts owners.)",
       forbid=[(r"b = a ;|b \( a \)|b \{ a \}", "unique_ptr can't be copied (that would make two owners); move it")]),
    cw("With `struct Point { int x, y; };`, make `a` on the stack holding {1, 2}, and `b` on the heap holding {3, 4}, "
       "owned by a `std::unique_ptr`.",
       [([r"Point a \{ 1 , 2 \}", r"Point a = \{ 1 , 2 \}", r"Point a \( 1 , 2 \)"], "Point a{1, 2} (a stack variable)"),
        ([r"std::make_unique < Point > \(", r"std::unique_ptr < Point > b \( new Point"], "std::make_unique<Point>(...)")],
       "Point a{1, 2};\nauto b = std::make_unique<Point>(Point{3, 4});",
       "a lives on the stack and dies at the end of the scope; b's Point lives on the heap and is deleted when the "
       "unique_ptr is destroyed. (std::make_unique<Point>(3, 4) also works in C++20.)"),
    cw("Make `class NoCopy` non-copyable: give it a public default constructor and `= delete` its copy constructor and "
       "copy assignment operator.",
       [(r"NoCopy \( const NoCopy & \) = delete", "NoCopy(const NoCopy&) = delete"),
        (r"NoCopy & operator= \( const NoCopy & \) = delete", "NoCopy& operator=(const NoCopy&) = delete"),
        (r"public :", "public: (class members are private by default)")],
       "class NoCopy {\npublic:\n    NoCopy() = default;\n    NoCopy(const NoCopy&) = delete;\n    NoCopy& operator=(const NoCopy&) = delete;\n};",
       "= delete makes any use a compile error. Rule of three/five: if a class manages a resource, decide about the "
       "destructor, copy constructor, copy assignment (and the two moves) together."),
    cw("Declare `struct Point` with `int x, y;` (public) and `class Account` with `double balance;` (private), without "
       "writing any `public:` or `private:` labels.",
       [(r"struct Point \{", "struct Point { ... }"), (r"int x , y ;|int x ; int y ;", "int x, y;"),
        (r"class Account \{ double balance ; \}", "class Account { double balance; }")],
       "struct Point { int x, y; };\nclass Account { double balance; };",
       "The only difference between struct and class is the default access: public for struct, private for class.",
       forbid=[(r"public :|private :", "the point is to rely on the defaults, without access labels")]),
    cw("Print the numbers 0 to n - 1, one per line, without flushing the stream on every line.",
       [(r"for \(", "a for loop"), (r"std::cout << \w+ << ['\"]\\n['\"]", "std::cout << i << '\\n'")],
       "for (int i = 0; i < n; ++i)\n    std::cout << i << '\\n';",
       "std::endl writes '\\n' AND flushes; flushing on every line is slow when printing a lot.",
       forbid=[(r"std::endl", "std::endl flushes the stream every line; use '\\n'")]),
    cw("With `std::unordered_map<std::string, int> ages`, set ages[\"ann\"] to 31, then set `bool has_bob` to whether "
       "\"bob\" is a key, without inserting it.",
       [(r"ages \[ \"ann\" \] = 31", "ages[\"ann\"] = 31"),
        ([r"bool has_bob = ages\.find \( \"bob\" \) != ages\.end \( \)", r"bool has_bob = ages\.count \( \"bob\" \)",
          r"bool has_bob = ages\.contains \( \"bob\" \)"], "ages.find(\"bob\") != ages.end()")],
       "ages[\"ann\"] = 31;\nbool has_bob = ages.find(\"bob\") != ages.end();   // or ages.contains(\"bob\") in C++20",
       "unordered_map is a hash table: O(1) average lookups (std::map is a sorted tree: O(log n)).",
       forbid=[(r"ages \[ \"bob\" \]", "ages[\"bob\"] would insert \"bob\" with value 0")]),
    cw("Write `struct Meters` with a `double value` and an `explicit` constructor from `double` "
       "(so `Meters m = 5.0;` won't compile, but `Meters m(5.0);` will).",
       [(r"explicit Meters \( double \w+ \)", "explicit Meters(double v)"), (r"double value", "double value")],
       "struct Meters {\n    double value;\n    explicit Meters(double v) : value(v) {}\n};",
       "explicit stops the constructor being used for silent conversions, like passing 5.0 where a Meters is expected."),
    cw("`a` and `b` are ints that may be near `INT_MAX`. Set `long long sum` to their exact sum.",
       [([r"long long sum = static_cast < long long > \( (a|b) \)", r"long long sum = \( long long \) ?\(? ?(a|b)",
          r"long long sum = 1LL \* (a|b)", r"long long sum = (a|b) \+ static_cast < long long > \(", r"long long sum = (a|b) \+ \( long long \)",
          r"long long sum = (a|b) \+ 0LL"], "converting one operand to long long BEFORE adding")],
       "long long sum = static_cast<long long>(a) + b;",
       "a + b is computed in int, and signed overflow is undefined behavior, before any conversion to long long happens.",
       forbid=[(r"long long sum = a \+ b ;|long long sum = b \+ a ;", "a + b is added as ints first, so it can overflow")]),
    cw("Print every string in `std::vector<std::string> names`, one per line, without copying any of them, using a range-for loop.",
       [(r"for \( const (auto|std::string) & \w+ : names \)", "for (const auto& name : names)"), (r"std::cout <<", "printing with std::cout")],
       "for (const auto& name : names)\n    std::cout << name << '\\n';",
       "auto& binds a reference to each element (no copy); const says you won't change them.",
       forbid=[(r"for \( (const )?(auto|std::string) \w+ :", "without &, each string is copied")]),
    cw("Remove every negative number from `std::vector<int> v`, using `std::remove_if` with `erase` (or C++20's `std::erase_if`).",
       [([r"v\.erase \( std::remove_if \( v\.begin \( \) , v\.end \( \) ,", r"std::erase_if \( v ,"], "v.erase(std::remove_if(...), v.end())"),
        (r"< 0", "a negative test (x < 0)")],
       "v.erase(std::remove_if(v.begin(), v.end(), [](int x) { return x < 0; }), v.end());",
       "Erasing inside a loop invalidates the iterator you're on; remove_if moves the kept items forward in one pass, then "
       "erase trims the tail once."),
    cw("Write the include guard for a header `point.h` around `struct Point { int x, y; };` so it can't be included twice "
       "in one file (`#ifndef` style, or `#pragma once`).",
       [([r"#ifndef (\w+)[\s\S]*#define \1[\s\S]*#endif", r"#pragma once"], "#ifndef POINT_H / #define POINT_H / ... / #endif"),
        (r"struct Point", "the struct inside the guard")],
       "#ifndef POINT_H\n#define POINT_H\n\nstruct Point { int x, y; };\n\n#endif",
       "Without it, including point.h twice (directly or through other headers) redefines Point: a compile error."),
    cw("Declare an abstract `struct Animal` with a pure virtual `std::string sound() const` and a virtual destructor.",
       [(r"virtual std::string sound \( \) const = 0 ;", "virtual std::string sound() const = 0;"), (r"virtual ~Animal \( \)", "virtual ~Animal()")],
       "struct Animal {\n    virtual std::string sound() const = 0;\n    virtual ~Animal() = default;\n};",
       "= 0 makes the function pure virtual and the class abstract: you can't create an Animal, only derived classes that override sound()."),
    cw("Write a `constexpr` function `square(int x)`, and use it to size an array `arr` with `square(4)` elements.",
       [(r"constexpr int square \( int \w+ \)", "constexpr int square(int x)"), (r"int arr \[ square \( 4 \) \]", "int arr[square(4)]")],
       "constexpr int square(int x) { return x * x; }\nint arr[square(4)];",
       "constexpr lets the call run at compile time, and array sizes must be compile-time constants."),
    cw("Write two overloads of `void take(...)`: one for lvalues (`const std::string&`) that copies into a local "
       "`std::string kept`, and one for rvalues (`std::string&&`) that moves into it.",
       [(r"void take \( const std::string & \w+ \)", "void take(const std::string& s)"),
        (r"void take \( std::string && \w+ \)", "void take(std::string&& s)"), (r"std::move \( \w+ \)", "std::move in the && version")],
       "void take(const std::string& s) { std::string kept = s; }\nvoid take(std::string&& s) { std::string kept = std::move(s); }",
       "An lvalue has a name you can use again, so it's copied; an rvalue is a temporary nobody else can see, so it's safe to steal from."),
    cw("Write `void swap_ints(int& a, int& b)` that swaps the caller's two ints through the references (no `std::swap`).",
       [(r"void swap_ints \( int & a , int & b \)", "void swap_ints(int& a, int& b)"), (r"int \w+ = (a|b) ;", "a temporary: int tmp = a;"),
        (r"\ba = b ;|\bb = a ;", "assigning one to the other")],
       "void swap_ints(int& a, int& b) {\n    int tmp = a;\n    a = b;\n    b = tmp;\n}",
       "In a declaration, & makes a reference; in an expression, &x takes an address and a & b is bitwise AND.",
       forbid=[(r"\bstd::swap \(", "write the swap yourself")]),
    cw("`p` points at the first of `n` ints. Add them all into `int total` using pointer arithmetic only (no `[]`).",
       [(r"int total = 0", "int total = 0"), ([r"\* ?p \+\+", r"\* ?\( ?p \+ \w+ ?\)", r"\* ?p ;[\s\S]*\+\+ ?p"], "*p++ (read, then advance)")],
       "int total = 0;\nfor (int i = 0; i < n; ++i)\n    total += *p++;",
       "*p++ reads the int p points at, then moves p to the next int (postfix ++ binds tighter than *, but returns the old pointer).",
       forbid=[(r"p \[", "use pointer arithmetic, not p[i]")]),
]


# ---------- mode entry point ----------

def cpp_question():
    kind = random.choices(["bug", "write", "algorithm", "output", "concept", "classes"], weights=[3, 5, 4, 3, 3, 3])[0]
    if kind == "classes":
        return pick(cpp_oop.ALL)  # constructors, inheritance, operator overloading, lambdas
    if kind == "algorithm":
        return algorithm_question()
    if kind == "bug":
        return bug()
    if kind == "write":
        return pick(WRITE)
    if kind == "output":
        return output_question()
    return pick(KNOWLEDGE)


def cpp_mode():
    ask_in_terminal(cpp_question())
