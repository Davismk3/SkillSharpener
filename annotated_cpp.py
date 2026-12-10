"""Model answers for the C++ write-code questions, with a comment explaining every line.

coding.annotate() matches these to the questions by their code (comments ignored), so the code lines here must
stay identical to the model answers in cpp_questions.py and cpp_algorithms.py."""

ANNOTATED = [
    # ---------- cpp_questions.py ----------
    r"""
// int* declares p as "pointer to int"; &x is the address of x, so p now
// holds where x lives in memory (*p reads or writes x itself)
int* p = &x;
""",
    r"""
// int& declares r as a reference: another name for x, not a copy;
// it must be bound when it's created and can never be re-bound,
// so every use of r afterwards reads or writes x
int& r = x;
""",
    r"""
// *p dereferences the pointer: it IS the int p points at (x),
// so assigning to *p stores 10 in x (p = 10 would change the pointer)
*p = 10;
""",
    r"""
// std::vector<int> v(5) uses the (count) constructor: 5 elements, each
// value-initialized to 0 (v(5, 0) says the 0 explicitly); careful,
// v{5} with braces would make ONE element whose value is 5
std::vector<int> v(5);   // or v(5, 0)
""",
    r"""
// range-for visits every element; auto& makes x a reference to the
// element itself (plain auto would be a copy, and v wouldn't change),
// and x *= 2 doubles it in place
for (auto& x : v) x *= 2;
""",
    r"""
// std::make_unique<Widget>() allocates a Widget on the heap with its
// default constructor and returns a std::unique_ptr<Widget> that owns it;
// auto deduces that type; the Widget is deleted automatically when w goes
// out of scope (no new/delete written by hand)
auto w = std::make_unique<Widget>();
""",
    r"""
// a lambda: [] captures nothing, (int x) is the parameter list, and the
// body returns x * x; auto is needed because every lambda has its own
// unnamed type
auto sq = [](int x) { return x * x; };
// call it like a function: y = 49
int y = sq(7);
""",
    r"""
// std::sort(first, last, comp) sorts the range [v.begin(), v.end());
// comp(a, b) must return true when a should come before b, and
// std::greater<int>() returns a > b, so bigger numbers come first
std::sort(v.begin(), v.end(), std::greater<int>());
// sorting through reverse iterators (rbegin/rend) in ascending order also
// leaves the vector in descending order
// or: std::sort(v.rbegin(), v.rend());
""",
    r"""
// a declaration (no body): returns int; const std::vector<int>& passes
// the vector by reference (no copy is made) and const forbids modifying it
// through v: the usual way to pass a big object you only read
int total(const std::vector<int>& v);
""",
    r"""
// std::move(a) casts a to an rvalue ("you may steal from me"), so
// std::string's move constructor is chosen: b takes over a's character
// buffer instead of copying it; a is left valid but unspecified (usually
// empty), so don't rely on its value afterwards
std::string b = std::move(a);
""",
    r"""
// structured bindings: each element of a std::map is a
// std::pair<const std::string, int>, and [key, value] unpacks it into two
// names; const auto& avoids copying each pair; a std::map is visited in
// sorted key order
for (const auto& [key, value] : m)
    // print the key, a space, the value and a newline ("\n" doesn't flush
    // the stream, so it's faster than std::endl in a loop)
    std::cout << key << " " << value << "\n";
""",
    r"""
// read right to left: p is a const pointer (the second const: p can't be
// re-pointed) to an int that is const (the first const: x can't be changed
// through p); &x is x's address
const int* const p = &x;
""",
    r"""
// std::find(first, last, value) returns an iterator to the first element
// equal to 3, or last (v.end()) if there isn't one; comparing that with
// v.end() turns the result into true/false
bool found = std::find(v.begin(), v.end(), 3) != v.end();
""",
    r"""
// new int[n] allocates an array of n ints on the heap (left uninitialized)
// and returns a pointer to the first one
int* a = new int[n];
// ... use a[0] to a[n - 1] here ...
// ...
// memory from new[] must be freed with delete[] (plain delete is undefined
// behavior); in real code prefer std::vector<int> a(n), which frees itself
delete[] a;
""",
    r"""
// a function template: T stands for any type; the compiler writes a
// separate version for each type mx is called with
template <typename T>
// takes two values of the same type T and returns the larger one: the
// conditional operator ?: picks a when a > b, otherwise b
T mx(T a, T b) { return a > b ? a : b; }
""",
    r"""
// std::swap exchanges the values of a and b (it takes both by reference,
// so the originals change); from <utility>
std::swap(a, b);
""",
    r"""
// std::make_shared<int>(5) allocates an int holding 5 together with its
// reference-count block, and returns a std::shared_ptr<int> owning it
auto p = std::make_shared<int>(5);
// copying a shared_ptr adds an owner: p and q now point at the same int,
// and it's freed only when the last owner is destroyed
auto q = p;   // use_count() is now 2
""",
    r"""
// std::getline(stream, string) reads characters up to the next newline
// (removing the newline) into line, spaces included; std::cin >> line
// would stop at the first space
std::getline(std::cin, line);
""",
    r"""
// a class: members are private unless a public: section says otherwise
class Counter {
    // private data member with a default value; only Counter's own
    // functions can touch it
    int count = 0;
// everything after this label is accessible from outside the class
public:
    // a member function returning count; const after the parameter list
    // promises it doesn't modify the object, so it can be called on a
    // const Counter
    int get() const { return count; }
// a class definition ends with a semicolon
};
""",

    # ---------- cpp_algorithms.py ----------
    r"""
// std::accumulate(first, last, init) adds every element to init and
// returns the total; the type of init (0, an int) is the type of the sum,
// so use 0LL for a long long sum or 0.0 for doubles
int total = std::accumulate(v.begin(), v.end(), 0);   // #include <numeric>
""",
    r"""
// std::reverse(first, last) reverses the range in place by swapping
// pairs from both ends inward
std::reverse(v.begin(), v.end());
""",
    r"""
// sort first: std::unique only removes duplicates that sit next to each
// other, and sorting puts equal values side by side
std::sort(v.begin(), v.end());
// std::unique moves one copy of each value to the front and returns an
// iterator to the new logical end; it can't change the vector's size, so
// erase(that iterator, v.end()) removes the leftover elements after it
v.erase(std::unique(v.begin(), v.end()), v.end());
""",
    r"""
// std::max_element(first, last) returns an iterator to the largest element
// (the first one if tied); * dereferences it to get the value (v must not
// be empty, or that would dereference v.end())
int big = *std::max_element(v.begin(), v.end());
""",
    r"""
// std::count_if(first, last, pred) counts the elements for which pred
// returns true; the lambda [](int x) { return x % 2 == 0; } is true for
// even numbers (% is the remainder)
int evens = std::count_if(v.begin(), v.end(), [](int x) { return x % 2 == 0; });
""",
    r"""
// std::sort with a custom comparator: it must return true when a should
// come before b; each element is a std::pair, .second is the score, and
// a.second > b.second puts higher scores first
std::sort(scores.begin(), scores.end(),
          // const auto& takes each pair by reference without copying it
          [](const auto& a, const auto& b) { return a.second > b.second; });
""",
    r"""
// std::priority_queue<T, Container, Compare>: a heap stored in a vector;
// the default comparator (std::less) puts the LARGEST on top; passing
// std::greater<int> flips it, so top() is the smallest: a min-heap
std::priority_queue<int, std::vector<int>, std::greater<int>> pq;
""",
    r"""
// a hash map from word to count (average O(1) lookups, no ordering)
std::unordered_map<std::string, int> counts;
// visit every word without copying it (const auto&); counts[w] inserts 0
// the first time a word is seen, so ++ always has something to add to
for (const auto& w : words) ++counts[w];
""",
    r"""
// std::iota(first, last, value) writes value, value + 1, value + 2, ... into
// the range, so v becomes 0, 1, ..., n - 1
std::iota(v.begin(), v.end(), 0);   // #include <numeric>
""",
    r"""
// std::find returns an iterator to the first element equal to target, or
// v.end() if there's none; auto saves spelling out the iterator type
auto it = std::find(v.begin(), v.end(), target);
// not found -> -1; otherwise subtracting v.begin() from the iterator gives
// its position (vector iterators support subtraction)
int idx = it == v.end() ? -1 : it - v.begin();
""",
    r"""
// takes s by non-const reference, so it reverses the caller's string
void rev(std::string& s) {
    // i starts at the front, j at the back (the (int) cast avoids unsigned
    // trouble when s is empty: size() - 1 would wrap to a huge number);
    // stop when they meet in the middle; ++i, --j moves both every round
    for (int i = 0, j = (int)s.size() - 1; i < j; ++i, --j)
        // exchange the two characters at the ends of the unreversed part
        std::swap(s[i], s[j]);
}
""",
    r"""
// std::is_sorted(first, last) returns true if every element is <= the next
// one (ascending order); it stops at the first pair that's out of order
bool ok = std::is_sorted(v.begin(), v.end());
""",
]

# ---------- cpp_questions.py: concept questions ----------
ANNOTATED += [
    r"""
// int& x is a reference: another name for the caller's variable, so the
// assignment changes their int (a plain int x would only change a copy)
void reset(int& x) { x = 0; }
""",
    r"""
// int* p is a pointer: it holds an address, which may be null
void reset_ptr(int* p) {
    // only dereference a pointer that points at something (nullptr is the
    // typed null pointer; *p on a null pointer is undefined behavior)
    if (p != nullptr) *p = 0;
}
""",
    r"""
// RAII: the object owns the resource for exactly its own lifetime
class File {
    // the handle being managed (private: class members default to private)
    std::FILE* f;
// the interface
public:
    // acquire in the constructor: store the handle (: f(f) initializes the
    // member from the parameter); explicit blocks accidental conversions
    explicit File(std::FILE* f) : f(f) {}
    // release in the destructor, which runs automatically when the File
    // goes out of scope, even during an exception, so it can't leak
    ~File() { if (f) std::fclose(f); }
// a class definition ends with a semicolon
};
""",
    r"""
// a struct: members are public by default
struct Circle {
    // the radius
    double r;
    // const after () promises area() won't modify the Circle, so it can be
    // called on a const Circle (or through a const Circle&)
    double area() const { return 3.14159 * r * r; }
// end of the struct
};
""",
    r"""
// the base class
struct Shape {
    // virtual: a call through a Shape& or Shape* runs the derived version
    virtual double area() const { return 0; }
    // a virtual destructor, so deleting a Square through a Shape* runs
    // Square's destructor too (= default: the compiler writes it)
    virtual ~Shape() = default;
// end of Shape
};
// Square inherits from Shape (struct inheritance is public by default)
struct Square : Shape {
    // Square's own data, with a default value
    double side = 0;
    // override: the compiler checks this really overrides a virtual base
    // function (a typo in the signature becomes an error, not a new function)
    double area() const override { return side * side; }
// end of Square
};
""",
    r"""
// a type holding a vector
struct Buffer {
    // the data we'd rather not copy
    std::vector<int> data;
    // the move constructor takes an rvalue reference (Buffer&&); std::move
    // casts other.data to an rvalue so vector's move constructor steals its
    // heap buffer (other.data is left empty); noexcept lets std::vector
    // move Buffers instead of copying them when it grows
    Buffer(Buffer&& other) noexcept : data(std::move(other.data)) {}
// end of Buffer
};
""",
    r"""
// unique_ptr can't be copied (there must be one owner), only moved:
// std::move(a) lets b take over the pointer, and a is left holding nullptr
std::unique_ptr<int> b = std::move(a);   // a is now nullptr
""",
    r"""
// a local variable: it lives on the stack and is destroyed automatically
// at the end of the enclosing scope; {1, 2} sets x and y
Point a{1, 2};
// make_unique allocates a Point on the heap (copying Point{3, 4} into it)
// and returns the unique_ptr that owns it; the Point is deleted when b is
// destroyed, so there's no manual delete
auto b = std::make_unique<Point>(Point{3, 4});
""",
    r"""
// a class that must never be copied
class NoCopy {
// these members are usable from outside
public:
    // = default: keep the compiler-written default constructor
    NoCopy() = default;
    // = delete: any attempt to copy-construct a NoCopy is a compile error
    NoCopy(const NoCopy&) = delete;
    // and so is copy-assigning one NoCopy to another
    NoCopy& operator=(const NoCopy&) = delete;
// end of the class
};
""",
    r"""
// struct members are public by default: anyone can read p.x
struct Point { int x, y; };
// class members are private by default: only Account's own code can touch
// balance; that default access is the ONLY difference between the two
class Account { double balance; };
""",
    r"""
// count i from 0 up to n - 1
for (int i = 0; i < n; ++i)
    // '\n' just ends the line; std::endl would also flush the stream every
    // time, which is slow when printing many lines
    std::cout << i << '\n';
""",
    r"""
// operator[] inserts the key if it's missing, then assigns 31
ages["ann"] = 31;
// find returns ages.end() when the key is absent, and never inserts
// (ages["bob"] would insert "bob" with 0 just by looking); lookups in an
// unordered_map (a hash table) are O(1) on average
bool has_bob = ages.find("bob") != ages.end();   // or ages.contains("bob") in C++20
""",
    r"""
// a small wrapper type for a distance
struct Meters {
    // the stored value
    double value;
    // explicit: this constructor can't be used for implicit conversions, so
    // Meters m = 5.0; and passing 5.0 where a Meters is expected won't
    // compile; Meters m(5.0); is fine (: value(v) initializes the member)
    explicit Meters(double v) : value(v) {}
// end of the struct
};
""",
    r"""
// convert a to long long FIRST: then b is converted too and the addition
// happens in 64 bits; (long long)(a + b) would add as ints, and signed int
// overflow is undefined behavior
long long sum = static_cast<long long>(a) + b;
""",
    r"""
// const auto& binds a reference to each string: no copy is made, and const
// promises not to modify it (plain auto would copy every string)
for (const auto& name : names)
    // print it on its own line
    std::cout << name << '\n';
""",
    r"""
// remove_if moves every element to KEEP (x >= 0) to the front and returns
// the new logical end; erase then deletes everything from there to end()
// (erasing inside a loop would invalidate the iterator you're using)
v.erase(std::remove_if(v.begin(), v.end(), [](int x) { return x < 0; }), v.end());
""",
    r"""
// if POINT_H isn't defined yet, this is the first include: keep going
// (on a second include it IS defined, so everything up to #endif is skipped)
#ifndef POINT_H
// define it, so any later include of this header is skipped
#define POINT_H

// the header's actual content
struct Point { int x, y; };

// end of the guarded region (#pragma once at the top does the same job)
#endif
""",
    r"""
// an abstract base class
struct Animal {
    // = 0 makes it pure virtual: no implementation here, so Animal can't be
    // created; every concrete derived class must override sound()
    virtual std::string sound() const = 0;
    // virtual destructor, needed whenever objects are deleted through an
    // Animal*
    virtual ~Animal() = default;
// end of the struct
};
""",
    r"""
// constexpr: the function can run at compile time when its argument is a
// compile-time constant (it can still be called at run time too)
constexpr int square(int x) { return x * x; }
// array sizes must be compile-time constants; square(4) is computed by the
// compiler, so this is an array of 16 ints
int arr[square(4)];
""",
    r"""
// chosen for lvalues (named objects you could use again): copy, don't steal
void take(const std::string& s) { std::string kept = s; }
// chosen for rvalues (temporaries, or std::move(x)): nobody else can see
// them, so it's safe to steal the contents with a move
void take(std::string&& s) { std::string kept = std::move(s); }
""",
    r"""
// int& parameters are references, so this swaps the caller's variables
void swap_ints(int& a, int& b) {
    // save a's value before it's overwritten
    int tmp = a;
    // a takes b's value
    a = b;
    // b takes a's original value
    b = tmp;
}
""",
    r"""
// the running sum starts at 0
int total = 0;
// visit the n ints, one per iteration
for (int i = 0; i < n; ++i)
    // *p++ reads the int p points at, then advances p to the next int
    // (postfix ++ applies to p and returns its old value, which * reads)
    total += *p++;
""",
]
