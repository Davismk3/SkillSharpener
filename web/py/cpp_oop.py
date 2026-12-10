"""C++ write-code questions on classes: constructors, member functions, inheritance, operator overloading and
lambdas. Checked for the key pieces (pattern_code_question); every model answer compiles (tools/check_cpp.py)."""
from coding import pattern_code_question

QUESTIONS = []  # (task, requirements, model, why, hint, forbid, wrap)


def cw(task, requirements, model, why="", hint=None, forbid=(), wrap=None):
    """wrap: for answers that are statements, the declarations they use; tools/check_cpp.py compiles wrap and the
    model answer together inside a function."""
    QUESTIONS.append((task, requirements, model.strip("\n"), why, hint, forbid, wrap))


def make(entry):
    task, requirements, model, why, hint, forbid, _ = entry
    return lambda: pattern_code_question(task, requirements, model, why, hint, cpp=True, forbid=forbid)

# ---------- constructors and member functions ----------

cw("Write `class Rect` with private `double w, h;`, a constructor `Rect(double w, double h)` that sets them with a "
   "member initializer list, and public const member functions `area()` and `perimeter()`.",
   [(r"class Rect", "class Rect"), (r"Rect \( double \w+ , double \w+ \) : \w+ \( \w+ \) , \w+ \( \w+ \)",
                                     "an initializer list: Rect(double w, double h) : w(w), h(h) {}"),
    (r"double area \( \) const", "double area() const"), (r"double perimeter \( \) const", "double perimeter() const"),
    (r"public :", "a public: section")],
   """
class Rect {
    double w, h;                                  // private: class members are private by default
public:
    Rect(double w, double h) : w(w), h(h) {}      // initializer list: members are built with these values
    double area() const { return w * h; }         // const: doesn't modify the Rect
    double perimeter() const { return 2 * (w + h); }
};
""", "The initializer list constructs members directly; assigning in the body would default-construct them first "
     "(and const or reference members can only be set in the list).")

cw("Give `struct Point { int x, y; ... };` two constructors: `Point(int x, int y)` setting both, and a default "
   "constructor that delegates to it with (0, 0).",
   [(r"Point \( int \w+ , int \w+ \) : x \( \w+ \) , y \( \w+ \)", "Point(int x, int y) : x(x), y(y) {}"),
    (r"Point \( \) : Point \( 0 , 0 \)", "a delegating constructor: Point() : Point(0, 0) {}")],
   """
struct Point {
    int x, y;
    Point(int x, int y) : x(x), y(y) {}   // the main constructor
    Point() : Point(0, 0) {}              // delegating: reuse the other constructor instead of repeating it
};
""", "A delegating constructor names another constructor of the same class in its initializer list.")

cw("Write `class Person` with a private `int age` and public `int get_age() const` and `void set_age(int a)`, where "
   "the setter ignores negative values.",
   [(r"int age", "a private int age"), (r"int get_age \( \) const", "int get_age() const"),
    (r"void set_age \( int \w+ \)", "void set_age(int a)"), (r"if \( \w+ >= 0 \)|if \( \w+ < 0 \) return", "a check for negative ages")],
   """
class Person {
    int age = 0;                                  // private: only member functions can touch it
public:
    int get_age() const { return age; }           // read access
    void set_age(int a) { if (a >= 0) age = a; }  // write access, with validation
};
""", "Keeping the data private and going through a setter lets the class keep its rules (no negative ages).")

cw("Write `class Robot` with a `static int count` (how many robots exist), incremented in the constructor and "
   "decremented in the destructor. Use C++17's `inline static` so no separate definition is needed.",
   [(r"inline static int count = 0|static inline int count = 0", "inline static int count = 0;"),
    (r"Robot \( \)", "a constructor Robot()"), (r"\+\+ ?count|count \+\+|count \+= 1", "++count in the constructor"),
    (r"~Robot \( \)", "a destructor ~Robot()"), (r"-- ?count|count --|count -= 1", "--count in the destructor")],
   """
class Robot {
public:
    inline static int count = 0;  // static: one variable shared by all Robots (inline: defined right here)
    Robot() { ++count; }          // one more robot
    ~Robot() { --count; }         // one fewer when it's destroyed
};
""", "A static member belongs to the class, not to each object; read it as Robot::count.")

cw("Write a copy constructor for `class Buffer { int* data; int n; ... };` that makes a deep copy: a new array of "
   "`n` ints with the same values (not a second pointer to the same array).",
   [(r"Buffer \( const Buffer & \w+ \)", "Buffer(const Buffer& other)"), (r"new int \[ \w+(\.n)? \]", "new int[other.n]"),
    ([r"std::copy \(", r"for \(", r"std::memcpy \("], "copying the values (std::copy or a loop)")],
   """
class Buffer {
    int* data;
    int n;
public:
    Buffer(const Buffer& other) : data(new int[other.n]), n(other.n) {   // our own array
        std::copy(other.data, other.data + n, data);                     // copy the values into it
    }
    ~Buffer() { delete[] data; }                                         // each Buffer frees only its own array
};
""", "The default copy constructor copies the pointer, so two Buffers would delete[] the same array.",
   forbid=[(r": data \( other\.data \)", "data(other.data) shares the array: that's a shallow copy")])

# ---------- inheritance ----------

cw("Write `class Person` with a `std::string name` and constructor `Person(std::string name)`, and `class Employee` "
   "deriving publicly from it, with a `double salary` and a constructor `Employee(std::string name, double salary)` "
   "that passes `name` on to `Person`'s constructor.",
   [(r"class Employee : public Person", "class Employee : public Person"),
    (r"Employee \( std::string \w+ , double \w+ \) : Person \(", "calling the base constructor: : Person(name)"),
    (r"salary \( \w+ \)", "salary(salary) in the initializer list")],
   """
class Person {
public:
    std::string name;
    Person(std::string name) : name(std::move(name)) {}
};

class Employee : public Person {        // public inheritance: an Employee is-a Person
public:
    double salary;
    Employee(std::string name, double salary)
        : Person(std::move(name)), salary(salary) {}   // base class first, then our own members
};
""", "The base class is constructed first, from the initializer list; without Person(name) there, C++ looks for "
     "Person() and fails, since there isn't one.")

cw("`struct Base` has `virtual std::string describe() const { return \"base\"; }`. Write `struct Derived : Base` "
   "whose `describe()` overrides it and returns the base version plus `\"+derived\"`.",
   [(r"struct Derived : (public )?Base", "struct Derived : Base"),
    (r"std::string describe \( \) const override", "std::string describe() const override"),
    (r"Base::describe \( \)", "calling the base version: Base::describe()")],
   """
struct Base {
    virtual std::string describe() const { return "base"; }
    virtual ~Base() = default;
};

struct Derived : Base {
    std::string describe() const override {
        return Base::describe() + "+derived";   // Base:: calls the parent's version, not this one again
    }
};
""", "Without Base::, describe() would call itself forever.")

cw("With `struct Shape { virtual double area() const = 0; virtual ~Shape() = default; };` and a `struct Circle : "
   "Shape` that has a constructor `Circle(double r)`, make a `std::vector` of `std::unique_ptr<Shape>` named `shapes` "
   "and add a `Circle` of radius 2 to it.",
   [(r"std::vector < std::unique_ptr < Shape > > shapes", "std::vector<std::unique_ptr<Shape>> shapes"),
    ([r"shapes\.push_back \( std::make_unique < Circle > \( 2(\.0)? \) \)",
      r"shapes\.emplace_back \( std::make_unique < Circle > \( 2(\.0)? \) \)",
      r"shapes\.emplace_back \( new Circle \( 2(\.0)? \) \)"], "shapes.push_back(std::make_unique<Circle>(2.0))")],
   """
std::vector<std::unique_ptr<Shape>> shapes;      // owns Shapes of any derived type
shapes.push_back(std::make_unique<Circle>(2.0)); // a unique_ptr<Circle> converts to unique_ptr<Shape>
// shapes[0]->area() calls Circle::area (virtual), and the virtual destructor frees the Circle correctly
""", "Storing Shape by value would slice off the Circle part; pointers keep the real type.",
   forbid=[(r"std::vector < Shape >", "a vector<Shape> slices objects (and Shape is abstract)")],
   wrap="struct Shape { virtual double area() const = 0; virtual ~Shape() = default; };\n"
        "struct Circle : Shape { double r; Circle(double r) : r(r) {} double area() const override { return 3.14 * r * r; } };")

cw("Write `class Account` with a `protected: double balance = 0;`, and `class Savings : public Account` with a "
   "public `void add_interest(double rate)` that multiplies the balance by `(1 + rate)`.",
   [(r"protected :", "a protected: section"), (r"class Savings : public Account", "class Savings : public Account"),
    (r"void add_interest \( double \w+ \)", "void add_interest(double rate)"),
    (r"balance \*= \( ?1 \+ \w+ ?\)|balance = balance \* \( ?1 \+ \w+ ?\)", "balance *= (1 + rate)")],
   """
class Account {
protected:                  // hidden from outside code, but visible to derived classes
    double balance = 0;
};

class Savings : public Account {
public:
    void add_interest(double rate) { balance *= (1 + rate); }   // allowed: balance is protected, not private
};
""", "private members are invisible even to derived classes; protected opens them to subclasses only.")

# ---------- operator overloading ----------

cw("Inside `struct Vec2 { double x, y; ... };`, write `operator+` as a const member function that returns a new "
   "`Vec2` with the summed components.",
   [(r"Vec2 operator\+ \( const Vec2 & \w+ \) const", "Vec2 operator+(const Vec2& o) const"),
    (r"x \+ \w+\.x", "adding the x components")],
   """
struct Vec2 {
    double x, y;
    Vec2 operator+(const Vec2& o) const {   // a + b calls a.operator+(b)
        return {x + o.x, y + o.y};          // a new Vec2; neither operand changes
    }
};
""", "Take the other operand by const reference and mark the function const: + shouldn't modify either side.")

cw("Inside `struct Vec2 { double x, y; ... };`, write `operator+=` that adds another `Vec2` in place and returns a "
   "reference to `*this` (so `a += b += c` works).",
   [(r"Vec2 & operator\+= \( const Vec2 & \w+ \)", "Vec2& operator+=(const Vec2& o)"),
    (r"x \+= \w+\.x", "x += o.x"), (r"return \* ?this", "return *this")],
   """
struct Vec2 {
    double x, y;
    Vec2& operator+=(const Vec2& o) {   // not const: it changes this object
        x += o.x;
        y += o.y;
        return *this;                   // *this is the object itself; return it by reference
    }
};
""", "Compound assignment modifies the left side and returns it by reference, like the built-in += does.")

cw("Make `struct Vec2 { double x, y; };` printable with `std::cout << v`, printing like `(1, 2)`: write the "
   "`operator<<` that takes a `std::ostream&` and returns it.",
   [(r"std::ostream & operator<< \( std::ostream & \w+ , const Vec2 & \w+ \)",
     "std::ostream& operator<<(std::ostream& os, const Vec2& v)"),
    (r"return \w+ (<<[^;]*)?;", "returning the stream (so << can chain)")],
   """
struct Vec2 { double x, y; };

// a free function: the left operand is the stream, not a Vec2, so it can't be a member of Vec2
std::ostream& operator<<(std::ostream& os, const Vec2& v) {
    os << "(" << v.x << ", " << v.y << ")";   // write to the given stream (not always std::cout)
    return os;                                  // returning it lets you chain: std::cout << a << b
}
""", "This is C++'s version of Python's __repr__/__str__. If it needs private members, declare it a friend.")

cw("Write `operator==` for `struct Point { int x, y; ... };` as a const member function comparing both fields.",
   [([r"bool operator== \( const Point & \w+ \) const", r"bool operator== \( const Point & \w+ \) const = default"],
     "bool operator==(const Point& o) const"),
    ([r"x == \w+\.x", r"= default"], "comparing the fields (x == o.x && y == o.y)")],
   """
struct Point {
    int x, y;
    bool operator==(const Point& o) const {   // p == q
        return x == o.x && y == o.y;
    }
    // since C++20, != is generated from ==; `bool operator==(const Point&) const = default;` writes this one for you
};
""", "Since C++20, a != b is rewritten to !(a == b) automatically.")

cw("Make `struct Version { int major, minor; ... };` sortable with `std::sort` (no comparator argument): write "
   "`operator<` comparing major, then minor. (Or default the C++20 spaceship operator `<=>`.)",
   [([r"bool operator< \( const Version & \w+ \) const", r"auto operator<=> \( const Version & \) const = default"],
     "bool operator<(const Version& o) const"),
    ([r"std::tie \(", r"major < \w+\.major", r"major != \w+\.major", r"= default"], "comparing major first, then minor")],
   """
struct Version {
    int major, minor;
    bool operator<(const Version& o) const {   // std::sort only needs <
        // std::tie makes tuples of references; tuples compare element by element
        return std::tie(major, minor) < std::tie(o.major, o.minor);
    }
    // or, in C++20: auto operator<=>(const Version&) const = default;   (all six comparisons)
};
""", "std::tie(a, b) < std::tie(c, d) is the easy way to compare several fields in order.")

cw("Write `class IntList` wrapping a `std::vector<int> items` with two `operator[]` overloads: one returning `int&` "
   "(so `list[0] = 5` works) and a const one returning `const int&` (for const IntLists).",
   [(r"int & operator\[ \] \( (std::size_t|size_t|int) \w+ \) \{", "int& operator[](std::size_t i)"),
    (r"const int & operator\[ \] \( (std::size_t|size_t|int) \w+ \) const", "const int& operator[](std::size_t i) const")],
   """
class IntList {
    std::vector<int> items;
public:
    int& operator[](std::size_t i) { return items[i]; }               // writable: list[0] = 5
    const int& operator[](std::size_t i) const { return items[i]; }   // chosen for const IntLists: read-only
};
""", "The const overload is what makes indexing work on a const IntList& parameter.")

cw("Write a function object `struct Multiplier` holding an `int k` with an `operator()` taking an `int` and "
   "returning `k * x`, so `Multiplier{3}(5)` is 15.",
   [(r"int operator\( \) \( int \w+ \) const", "int operator()(int x) const"), (r"int k", "an int k member"),
    (r"k \* \w+|\w+ \* k", "returning k * x")],
   """
struct Multiplier {
    int k;
    int operator()(int x) const { return k * x; }   // m(x) calls m.operator()(x)
};
// Multiplier{3}(5) == 15; a functor is like a lambda whose captured k is a named member
""", "A lambda is shorthand for exactly this: a struct with the captures as members and an operator().")

# ---------- lambdas ----------

cw("Set `int big` to how many elements of `std::vector<int> v` are greater than `int threshold`, using "
   "`std::count_if` with a lambda that captures `threshold` by value.",
   [(r"std::count_if \( v\.begin \( \) , v\.end \( \) ,", "std::count_if(v.begin(), v.end(), ...)"),
    (r"\[ (threshold|=) \] \( (int|auto|const int &|const auto &) \w+ \)", "a lambda capturing threshold: [threshold](int x)"),
    (r"> threshold", "x > threshold")],
   """
// [threshold] copies threshold into the lambda when it's created
int big = std::count_if(v.begin(), v.end(), [threshold](int x) { return x > threshold; });
""", "A lambda can only use local variables it captures: [threshold] by value, [&threshold] by reference.",
   wrap="std::vector<int> v; int threshold = 0;")

cw("Sum `std::vector<int> v` into `int total` (start it at 0) with `std::for_each` and a lambda that captures "
   "`total` by reference.",
   [(r"int total = 0", "int total = 0"), (r"std::for_each \(", "std::for_each(...)"),
    (r"\[ & ?(total)? \] \( (int|auto|const int &|const auto &) \w+ \)", "a lambda capturing by reference: [&total](int x)"),
    (r"total \+= \w+", "total += x")],
   """
int total = 0;
// [&total] captures a reference, so the lambda's += changes the real total
std::for_each(v.begin(), v.end(), [&total](int x) { total += x; });
""", "Captured by value ([total]), total would be a read-only copy inside the lambda.",
   forbid=[(r"\[ total \]", "[total] is a copy (and read-only): capture by reference with [&total]")],
   wrap="std::vector<int> v;")

cw("`struct Person { std::string name; int age; };` Sort `std::vector<Person> people` by age, youngest first, with "
   "`std::sort` and a lambda comparator.",
   [(r"std::sort \( people\.begin \( \) , people\.end \( \) ,", "std::sort(people.begin(), people.end(), ...)"),
    (r"\[ \] \( (const Person &|const auto &|Person|auto) \w+ , (const Person &|const auto &|Person|auto) \w+ \)",
     "a comparator lambda: [](const Person& a, const Person& b)"),
    (r"(\w+)\.age < (\w+)\.age", "return a.age < b.age")],
   """
std::sort(people.begin(), people.end(),
          [](const Person& a, const Person& b) { return a.age < b.age; });   // true when a goes first
""", "The comparator answers 'should a come before b?'. Taking const Person& avoids copying each Person.",
   wrap="struct Person { std::string name; int age; };\nstd::vector<Person> people;")

cw("Store a lambda that adds two ints in a `std::function<int(int, int)>` named `op`, then reassign `op` to a lambda "
   "that multiplies them.",
   [(r"std::function < int \( int , int \) > op = \[", "std::function<int(int, int)> op = [...]"),
    (r"op = \[ \] \( int \w+ , int \w+ \) \{ return \w+ \* \w+", "op = [](int a, int b) { return a * b; }")],
   """
std::function<int(int, int)> op = [](int a, int b) { return a + b; };   // any callable with this signature
op = [](int a, int b) { return a * b; };                                // a different lambda, same std::function
""", "Every lambda has its own unique type, so `auto` can't be reassigned to another lambda; std::function can hold "
     "any of them (at a small runtime cost).", wrap="")

cw("Write a lambda `next_id` that returns 1, 2, 3, ... on successive calls, keeping the counter inside the lambda "
   "with an init-capture and `mutable`.",
   [(r"auto next_id = \[ \w+ = 0 \] \( \) mutable", "auto next_id = [n = 0]() mutable"), (r"\+\+ ?\w+|\w+ \+\+|\+= 1", "incrementing it")],
   """
// [n = 0] creates a member n in the lambda; mutable lets operator() change it
auto next_id = [n = 0]() mutable { return ++n; };
// next_id() == 1, then 2, then 3
""", "Without mutable a lambda's operator() is const, so captured copies can't change.")

cw("Write a function `make_adder(int n)` that returns a lambda adding `n` to its argument (so `make_adder(3)(4)` is "
   "7). Capture `n` by value: a reference would dangle once `make_adder` returns.",
   [(r"auto make_adder \( int \w+ \)|std::function < int \( int \) > make_adder \( int \w+ \)", "auto make_adder(int n)"),
    (r"return \[ (n|=) \] \( int \w+ \)", "return [n](int x) ...")],
   """
auto make_adder(int n) {
    return [n](int x) { return x + n; };   // the lambda keeps its own copy of n
}
// [&n] would refer to make_adder's parameter, which is gone after it returns: undefined behavior
""", "Returned lambdas should capture by value.",
   forbid=[(r"\[ & ?n? \]", "capturing by reference dangles after make_adder returns")])

cw("Write a generic lambda `twice` that takes a value of any type and returns it added to itself (`twice(2)` is 4, "
   "`twice(std::string(\"ab\"))` is \"abab\").",
   [(r"auto twice = \[ \] \( (const )?auto & ?\w+ \)", "auto twice = [](const auto& x)"), (r"return (\w+) \+ \1", "return x + x")],
   """
// auto parameters make the lambda a template: each call type gets its own version
auto twice = [](const auto& x) { return x + x; };
""", "A generic lambda is the lambda version of a function template.")

ALL = [make(entry) for entry in QUESTIONS]
