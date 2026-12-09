"""C++ mode: find the bug, write a few lines (checked for the key pieces), what does this print, and general knowledge.

The expected outputs below were checked by compiling and running each snippet (tools/check_cpp.py)."""
import random

from coding import bug_question, choice_question, pattern_code_question, pick, same_output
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


write("Make p a pointer to the int x.",
      [(r"int \* p = & x", "int* p = &x")], "int* p = &x;", "& takes the address; * in a declaration makes a pointer type.")
write("Make r a reference to the int x.",
      [(r"int & r = x\b", "int& r = x")], "int& r = x;", "A reference is another name for x; it must be initialized and can't be re-seated.")
write("p is an int* pointing at x. Use p to set x to 10.",
      [(r"\* p = 10", "*p = 10")], "*p = 10;", "*p dereferences the pointer: it IS x.",
      forbid=[(r"(^|[^*])\bp = 10", "p = 10 changes the pointer itself, not x")])
write("Make v a vector of 5 ints, all 0.",
      [([r"std::vector < int > v \( 5 \)", r"std::vector < int > v \( 5 , 0 \)", r"std::vector < int > v \{ 0 , 0 , 0 , 0 , 0 \}",
         r"std::vector < int > v = \{ 0 , 0 , 0 , 0 , 0 \}", r"std::vector < int > v = std::vector < int > \( 5"],
        "std::vector<int> v(5)")],
      "std::vector<int> v(5);   // or v(5, 0)",
      "Careful: std::vector<int> v{5} is ONE element with value 5 (braces mean a list of elements).",
      forbid=[(r"v \{ 5 \}", "v{5} makes one element (5), not five zeros")])
write("Double every element of std::vector<int> v in place with a range-for loop.",
      [(r"for \( (auto|int) & \w+ : v \)", "a range-for by reference: for (auto& x : v)"), (r"\*= 2|= \w+ \* 2|= 2 \* \w+|\+= \w+", "doubling")],
      "for (auto& x : v) x *= 2;", "Without &, x is a copy and v doesn't change.")
write("Make a std::unique_ptr owning a new Widget (default constructed).",
      [([r"std::make_unique < Widget > \( \)", r"std::unique_ptr < Widget > \w+ \( new Widget"], "std::make_unique<Widget>()")],
      "auto w = std::make_unique<Widget>();", "make_unique avoids a raw new and is exception safe.")
write("Write a lambda sq that squares an int, and call it on 7.",
      [(r"\[ \] \( (int|auto) \w+ \)", "a lambda [](int x)"), (r"return \w+ \* \w+", "returning x * x"), (r"sq \( 7 \)", "calling sq(7)")],
      "auto sq = [](int x) { return x * x; };\nint y = sq(7);")
write("Sort std::vector<int> v in descending order.",
      [(r"std::sort \(", "std::sort(...)"),
       ([r"std::greater", r"\[ \] \( (int|auto|const int &|const auto &) \w+ , (int|auto|const int &|const auto &) \w+ \) \{ return \w+ > \w+",
         r"v\.rbegin \( \) , v\.rend \( \)"], "a descending comparison (std::greater<int>() or a > lambda)")],
      "std::sort(v.begin(), v.end(), std::greater<int>());\n// or: std::sort(v.rbegin(), v.rend());")
write("Declare a function total that takes a std::vector<int> without copying it, and can't modify it, returning an int.",
      [(r"int total \( const std::vector < int > &", "int total(const std::vector<int>& v)")],
      "int total(const std::vector<int>& v);", "const & = no copy, no modification. The usual way to pass big objects.")
write("Move the std::string a into a new string b (without copying the characters).",
      [(r"std::string b = std::move \( a \)|std::string b \( std::move \( a \) \)|std::string b \{ std::move \( a \) \}|auto b = std::move \( a \)",
        "std::string b = std::move(a)")],
      "std::string b = std::move(a);", "std::move just casts a to an rvalue so the move constructor is chosen; a is left valid but unspecified (usually empty).")
write("Loop over std::map<std::string, int> m and print each key and value, using structured bindings.",
      [(r"for \( (const )?auto & ?\[ \w+ , \w+ \] : m \)", "for (const auto& [key, value] : m)"), (r"std::cout", "printing with std::cout")],
      'for (const auto& [key, value] : m)\n    std::cout << key << " " << value << "\\n";')
write("Declare p: a pointer that can't be re-pointed, to an int x that can't be changed through it.",
      [([r"const int \* const p = & x", r"int const \* const p = & x"], "const int* const p = &x")],
      "const int* const p = &x;", "Read right to left: p is a const pointer to an int that's const.")
write("Check whether the value 3 is in std::vector<int> v (set bool found).",
      [([r"std::find \( v\.begin \( \) , v\.end \( \) , 3 \) != v\.end \( \)", r"std::ranges::find \( v , 3 \) != v\.end \( \)",
         r"std::count \( v\.begin \( \) , v\.end \( \) , 3 \)", r"std::ranges::contains \( v , 3 \)", r"std::any_of"],
        "std::find(v.begin(), v.end(), 3) != v.end()"), (r"bool found|auto found", "bool found = ...")],
      "bool found = std::find(v.begin(), v.end(), 3) != v.end();")
write("Allocate an array of n ints on the heap, then free it (raw new/delete).",
      [(r"new int \[ n \]", "new int[n]"), (r"delete \[ \] \w+", "delete[] (with brackets)")],
      "int* a = new int[n];\n// ...\ndelete[] a;", "In real code prefer std::vector<int> a(n).")
write("Write a function template mx(a, b) that returns the larger of two values of the same type T.",
      [(r"template < (typename|class) T >", "template <typename T>"), (r"T mx \( T \w+ , T \w+ \)|T mx \( const T & \w+ , const T & \w+ \)|auto mx \(", "T mx(T a, T b)"),
       (r"return", "a return")],
      "template <typename T>\nT mx(T a, T b) { return a > b ? a : b; }")
write("Swap the values of ints a and b using the standard library.",
      [(r"std::swap \( a , b \)", "std::swap(a, b)")], "std::swap(a, b);")
write("Make a std::shared_ptr to an int holding 5, and a second shared_ptr q that shares ownership.",
      [(r"std::make_shared < int > \( 5 \)", "std::make_shared<int>(5)"), (r"= \w+ ;|\( \w+ \) ;", "copying it into a second shared_ptr")],
      "auto p = std::make_shared<int>(5);\nauto q = p;   // use_count() is now 2")
write("Read a whole line of text from std::cin into the std::string line.",
      [(r"std::getline \( std::cin , line \)", "std::getline(std::cin, line)")], "std::getline(std::cin, line);",
      "std::cin >> line stops at the first space.")
write("Declare a class Counter with a private int count, and a public const member function get() that returns it.",
      [(r"class Counter", "class Counter"), (r"int count", "an int count member"), (r"public :", "a public: section"),
       (r"int get \( \) const", "int get() const")],
      "class Counter {\n    int count = 0;\npublic:\n    int get() const { return count; }\n};",
      "Class members are private by default; const after the parameter list promises get() won't modify the object.")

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
    code, expected, why = random.choice(OUTPUTS)
    prompt = f"What does this print?\n\n{code_block(code, 'cpp')}\n\n= ?: "

    def grade(response):
        if not response.strip():
            return RETRY, "Type what it prints."
        if same_output(response, expected) or same_output(response.replace(" ", ""), expected.replace(" ", "")):
            return CORRECT, f"Correct! {why}"
        return INCORRECT, f"Incorrect ({expected}). {why}"

    return Question(prompt, grade)


# ---------- general knowledge ----------

def k(question, right, wrongs, why, hint=None):
    return lambda: choice_question(question, right, wrongs, why, hint)


KNOWLEDGE = [
    k("Pointer vs reference?", "A reference must be bound when created, can't be null, and can't be re-seated; a pointer can do all three",
      ["They're the same thing", "References are faster pointers that can be null", "Pointers can't be changed after creation"],
      "Use references for 'always refers to something'; pointers when it's optional (nullptr) or changes."),
    k("What is RAII?", "Tie a resource's lifetime to an object: acquire in the constructor, release in the destructor",
      ["A garbage collector", "A way to allocate arrays", "Runtime type information"],
      "std::vector, std::unique_ptr, std::lock_guard, std::fstream all clean up automatically when they go out of scope."),
    k("What does `const` after a member function's parameter list mean, as in `int get() const`?",
      "The function promises not to modify the object (it can be called on const objects)",
      ["The return value is const", "The function can't be overridden", "The function is evaluated at compile time"],
      "Mark every member function that only reads as const."),
    k("What does `virtual` do on a member function?", "Calls through a base pointer/reference run the derived class's override",
      ["Makes the function abstract", "Makes it faster", "Prevents overriding"], "Add `override` in the derived class so the compiler checks the signature."),
    k("What does `std::move` actually do?", "Casts its argument to an rvalue, so a move constructor/assignment can be chosen",
      ["Moves the bytes to a new address", "Deletes the original", "Copies the object"], "The moving happens in the move constructor; std::move itself does nothing at run time."),
    k("`unique_ptr` vs `shared_ptr`?", "unique_ptr has exactly one owner (move-only); shared_ptr counts owners and frees at zero",
      ["shared_ptr is faster", "unique_ptr can be copied", "Both are garbage collected"], "Default to unique_ptr; use shared_ptr only for real shared ownership."),
    k("Why `nullptr` instead of `NULL` or `0`?", "nullptr has its own pointer type, so it can't be mistaken for an int in overloads",
      ["NULL doesn't exist in C++", "nullptr is faster", "0 can't be assigned to pointers"], "f(NULL) might call f(int); f(nullptr) calls the pointer overload."),
    k("Stack vs heap allocation?", "Stack: automatic, freed at end of scope, fast; heap (new / make_unique): lives until freed, flexible size",
      ["The heap is always faster", "Stack objects must be freed with delete", "They're the same memory"], "Prefer stack objects and containers; they clean up themselves."),
    k("The rule of three/five says…", "If you write a destructor, copy constructor or copy assignment, you probably need all of them (plus the two moves)",
      ["Classes should have at most five members", "Use at most three levels of inheritance", "Every class needs five constructors"],
      "Better still, the rule of zero: hold resources in RAII members (vector, unique_ptr) and write none of them."),
    k("`struct` vs `class`?", "Only the default access: struct members are public by default, class members private",
      ["structs can't have functions", "classes can't be inherited from", "structs live on the stack, classes on the heap"],
      "Convention: struct for plain data, class when there are invariants to protect."),
    k("`std::endl` vs `'\\n'`?", "Both end the line, but std::endl also flushes the stream (slower in loops)", ["They're identical", "'\\n' doesn't work on Windows",
      "std::endl adds two newlines"], "Use '\\n' by default."),
    k("Average lookup cost: `std::map` vs `std::unordered_map`?", "map: O(log n) (sorted tree); unordered_map: O(1) average (hash table)",
      ["Both O(1)", "map: O(1); unordered_map: O(log n)", "Both O(n)"], "map keeps keys sorted, which unordered_map doesn't."),
    k("What does `explicit` on a constructor do?", "Prevents implicit conversions through that constructor",
      ["Makes the constructor public", "Forces it to be inlined", "Requires all arguments"], "explicit Meters(double) stops a plain double silently becoming Meters."),
    k("What happens on signed int overflow?", "Undefined behavior: the compiler may assume it never happens",
      ["It wraps around like unsigned", "It throws an exception", "It saturates at INT_MAX"], "Unsigned overflow is defined (wraps); signed isn't."),
    k("What does `auto&` give you in `for (auto& x : v)`?", "A reference to each element, so you can modify v and avoid copies",
      ["A copy of each element", "A pointer to each element", "A const view"], "Use const auto& to read without copying."),
    k("When can a `std::vector`'s references/iterators become invalid?", "When it reallocates (e.g. push_back beyond capacity) or elements are erased/inserted before them",
      ["Never", "Only when the vector is destroyed", "Every time you read an element"], "reserve() up front if you need stable addresses while adding."),
    k("What's a header file's `#pragma once` (or include guard) for?", "Stops the same header being included twice in one translation unit",
      ["Makes the header compile faster on first include only", "Marks the main file", "Links the library"], "Double inclusion would redefine classes."),
    k("What does `= delete` do on a function?", "Makes any call to it a compile error (e.g. to forbid copying)", ["Deletes the object", "Frees its memory", "Makes it virtual"],
      "e.g. Widget(const Widget&) = delete; makes Widget non-copyable."),
    k("What is a pure virtual function (`virtual void f() = 0;`)?", "A function with no base implementation; the class becomes abstract",
      ["A function that can't be overridden", "A function returning 0", "A static function"], "Derived classes must override it before they can be instantiated."),
    k("What does `constexpr` mean for a variable or function?", "It can be evaluated at compile time", ["It's a constant pointer",
      "It's evaluated lazily", "It can't be called at run time"], "constexpr functions can still run at run time when given run-time arguments."),
    k("lvalue vs rvalue, roughly?", "An lvalue has a name/address you can refer to again; an rvalue is a temporary", ["lvalues are on the left of every =",
      "rvalues are read-only references", "They're two kinds of pointers"], "Move semantics let you steal from rvalues because nobody else can see them."),
    k("What does `&` mean in each?\n`int& r = x;`   `int* p = &x;`   `a & b`", "reference type; address-of; bitwise AND",
      ["address-of; reference; logical AND", "all three mean reference", "pointer; address-of; logical AND"], "Same symbol, three jobs depending on context."),
    k("What does `*p++` do (`p` is an `int*`)?", "Reads the int p points at, then advances p to the next int", ["Increments the int p points at",
      "Advances p, then reads", "Doubles the value"], "Postfix ++ binds tighter than *; to increment the value write (*p)++."),
]


# ---------- mode entry point ----------

def cpp_question():
    kind = random.choices(["bug", "write", "output", "knowledge"], weights=[3, 3, 3, 3])[0]
    if kind == "bug":
        return bug()
    if kind == "write":
        return pick(WRITE)
    if kind == "output":
        return output_question()
    return pick(KNOWLEDGE)


def cpp_mode():
    ask_in_terminal(cpp_question())
