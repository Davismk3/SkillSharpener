"""Trig and vector calculus identities: the reference in the side panel's Identities section, and the yes/no
"are these equal?" vector calculus questions built from them.

f, g are scalar fields and F, G, H vector fields (smooth). tools/check_identities.py checks every claim below
with sympy on random polynomial fields."""
import random

from question import CORRECT, INCORRECT, RETRY, Question

TRIG = [
    ("Pythagorean", ["sin²x + cos²x = 1", "1 + tan²x = sec²x", "1 + cot²x = csc²x"]),
    ("Double angle", ["sin(2x) = 2 sin x cos x", "cos(2x) = cos²x - sin²x = 2cos²x - 1 = 1 - 2sin²x",
                      "tan(2x) = 2tan x / (1 - tan²x)"]),
    ("Half angle (power reducing)", ["sin²x = (1 - cos 2x)/2", "cos²x = (1 + cos 2x)/2",
                                     "tan²x = (1 - cos 2x)/(1 + cos 2x)"]),
    ("Sum and difference", ["sin(a ± b) = sin a cos b ± cos a sin b", "cos(a ± b) = cos a cos b ∓ sin a sin b",
                            "tan(a ± b) = (tan a ± tan b)/(1 ∓ tan a tan b)"]),
    ("Product to sum", ["2 sin a cos b = sin(a + b) + sin(a - b)", "2 cos a cos b = cos(a + b) + cos(a - b)",
                        "2 sin a sin b = cos(a - b) - cos(a + b)"]),
    ("Symmetry", ["sin(-x) = -sin x", "cos(-x) = cos x", "sin(π/2 - x) = cos x"]),
    ("Derivatives", ["(sin x)' = cos x,  (cos x)' = -sin x", "(tan x)' = sec²x,  (sec x)' = sec x tan x",
                     "(arcsin x)' = 1/√(1 - x²),  (arctan x)' = 1/(1 + x²)"]),
    ("Integrals", ["∫ tan x dx = -ln|cos x|", "∫ sec x dx = ln|sec x + tan x|",
                   "∫ dx/(a² + x²) = (1/a) arctan(x/a)", "∫ dx/√(a² - x²) = arcsin(x/a)"]),
]

VECTOR = [
    ("Zero identities", ["∇·(∇×F) = 0   (div of a curl)", "∇×(∇f) = 0   (curl of a gradient)",
                         "∇·(∇f × ∇g) = 0"]),
    ("Second derivatives", ["∇·(∇f) = ∇²f", "∇×(∇×F) = ∇(∇·F) - ∇²F"]),
    ("Product rules", ["∇(fg) = f∇g + g∇f", "∇·(fF) = f(∇·F) + F·∇f", "∇×(fF) = f(∇×F) + ∇f × F",
                       "∇·(F×G) = G·(∇×F) - F·(∇×G)", "∇×(F×G) = F(∇·G) - G(∇·F) + (G·∇)F - (F·∇)G",
                       "∇(F·G) = (F·∇)G + (G·∇)F + F×(∇×G) + G×(∇×F)", "∇²(fg) = f∇²g + 2∇f·∇g + g∇²f"]),
    ("Algebra", ["F×G = -G×F,  F×F = 0", "F·(G×H) = G·(H×F) = H·(F×G)", "F×(G×H) = G(F·H) - H(F·G)   (BAC - CAB)"]),
    ("Integral theorems", ["∭ ∇·F dV = ∯ F·n dS   (divergence)", "∬ (∇×F)·n dS = ∮ F·dr   (Stokes)"]),
]


def reference():
    """The Identities section: [(kind, text)] with kind "title", "group", "line" or "note"."""
    out = []
    for title, groups in (("Trig identities", TRIG), ("Vector calculus identities", VECTOR)):
        out.append(("title", title))
        for name, lines in groups:
            out.append(("group", name))
            out += [("line", line) for line in lines]
    out.append(("note", "f, g: scalar fields;  F, G, H: vector fields"))
    return out


# Each claim: (left side, right side, is it true?, the true identity, why).
# The code names (for tools/check_identities.py): grad, div, curl, lap, dot, cross, adv(F, G) = (F·∇)G.
CLAIMS = [
    ("∇·(∇×F)", "0", True, "∇·(∇×F) = 0", "Mixed partials cancel in pairs: div of a curl is always 0.",
     "div(curl(F))", "0"),
    ("∇·(∇×F)", "∇²F", False, "∇·(∇×F) = 0", "div of a curl is always 0 (and ∇²F would be a vector, not a scalar).",
     None, None),
    ("∇×(∇f)", "0", True, "∇×(∇f) = 0", "A gradient field has no curl (mixed partials are equal).",
     "curl(grad(f))", "zero"),
    ("∇×(∇f)", "∇²f", False, "∇×(∇f) = 0", "The curl of a gradient is the zero vector; ∇·(∇f) is ∇²f.", None, None),
    ("∇·(∇f)", "∇²f", True, "∇·(∇f) = ∇²f", "That's the definition of the Laplacian.", "div(grad(f))", "lap(f)"),
    ("∇(fg)", "f∇g + g∇f", True, "∇(fg) = f∇g + g∇f", "The product rule, one component at a time.",
     "grad(f*g)", "vadd(vscale(f, grad(g)), vscale(g, grad(f)))"),
    ("∇·(fF)", "f(∇·F) + F·∇f", True, "∇·(fF) = f(∇·F) + F·∇f", "Product rule: differentiate f, then F.",
     "div(vscale(f, F))", "f*div(F) + dot(F, grad(f))"),
    ("∇·(fF)", "f(∇·F)", False, "∇·(fF) = f(∇·F) + F·∇f", "f isn't constant, so its derivatives add F·∇f.",
     "div(vscale(f, F))", "f*div(F)"),
    ("∇·(fF)", "f(∇·F) - F·∇f", False, "∇·(fF) = f(∇·F) + F·∇f", "Both product-rule terms come with a plus sign.",
     "div(vscale(f, F))", "f*div(F) - dot(F, grad(f))"),
    ("∇×(fF)", "f(∇×F) + ∇f × F", True, "∇×(fF) = f(∇×F) + ∇f × F", "Product rule; ∇f comes first in the cross product.",
     "curl(vscale(f, F))", "vadd(vscale(f, curl(F)), cross(grad(f), F))"),
    ("∇×(fF)", "f(∇×F) + F × ∇f", False, "∇×(fF) = f(∇×F) + ∇f × F",
     "Order matters in a cross product: F × ∇f = -(∇f × F).",
     "curl(vscale(f, F))", "vadd(vscale(f, curl(F)), cross(F, grad(f)))"),
    ("∇·(F×G)", "G·(∇×F) - F·(∇×G)", True, "∇·(F×G) = G·(∇×F) - F·(∇×G)",
     "Each field's curl is dotted with the other one, with a minus on the second.",
     "div(cross(F, G))", "dot(G, curl(F)) - dot(F, curl(G))"),
    ("∇·(F×G)", "G·(∇×F) + F·(∇×G)", False, "∇·(F×G) = G·(∇×F) - F·(∇×G)",
     "The second term has a minus sign (it comes from swapping the order in the cross product).",
     "div(cross(F, G))", "dot(G, curl(F)) + dot(F, curl(G))"),
    ("∇·(F×G)", "0", False, "∇·(F×G) = G·(∇×F) - F·(∇×G)",
     "It's 0 only when both fields are curl-free (e.g. two gradients: ∇·(∇f × ∇g) = 0).",
     "div(cross(F, G))", "0"),
    ("∇·(∇f × ∇g)", "0", True, "∇·(∇f × ∇g) = 0", "Use ∇·(F×G) = G·(∇×F) - F·(∇×G): both curls of gradients are 0.",
     "div(cross(grad(f), grad(g)))", "0"),
    ("∇×(f∇f)", "0", True, "∇×(f∇f) = 0", "∇×(f∇f) = f(∇×∇f) + ∇f × ∇f, and both terms are 0.",
     "curl(vscale(f, grad(f)))", "zero"),
    ("∇×(f∇g)", "∇f × ∇g", True, "∇×(f∇g) = ∇f × ∇g", "f(∇×∇g) is 0, leaving ∇f × ∇g.",
     "curl(vscale(f, grad(g)))", "cross(grad(f), grad(g))"),
    ("∇×(∇×F)", "∇(∇·F) - ∇²F", True, "∇×(∇×F) = ∇(∇·F) - ∇²F", "curl of curl = grad of div minus the vector Laplacian.",
     "curl(curl(F))", "vsub(grad(div(F)), vlap(F))"),
    ("∇×(∇×F)", "∇(∇·F) + ∇²F", False, "∇×(∇×F) = ∇(∇·F) - ∇²F", "The vector Laplacian is subtracted.",
     "curl(curl(F))", "vadd(grad(div(F)), vlap(F))"),
    ("∇×(∇×F)", "∇²F - ∇(∇·F)", False, "∇×(∇×F) = ∇(∇·F) - ∇²F", "That's the right identity with the sign flipped.",
     "curl(curl(F))", "vsub(vlap(F), grad(div(F)))"),
    ("∇·(f∇g)", "f∇²g + ∇f·∇g", True, "∇·(f∇g) = f∇²g + ∇f·∇g", "∇·(fF) with F = ∇g.",
     "div(vscale(f, grad(g)))", "f*lap(g) + dot(grad(f), grad(g))"),
    ("∇·(f∇g)", "f∇²g", False, "∇·(f∇g) = f∇²g + ∇f·∇g", "The ∇f·∇g term is missing.",
     "div(vscale(f, grad(g)))", "f*lap(g)"),
    ("∇²(fg)", "f∇²g + g∇²f", False, "∇²(fg) = f∇²g + 2∇f·∇g + g∇²f", "Like (fg)'' = f''g + 2f'g' + fg'': the cross term is missing.",
     "lap(f*g)", "f*lap(g) + g*lap(f)"),
    ("∇²(fg)", "f∇²g + 2∇f·∇g + g∇²f", True, "∇²(fg) = f∇²g + 2∇f·∇g + g∇²f", "Apply ∇· to ∇(fg) = f∇g + g∇f.",
     "lap(f*g)", "f*lap(g) + 2*dot(grad(f), grad(g)) + g*lap(f)"),
    ("∇×(F×G)", "F(∇·G) - G(∇·F) + (G·∇)F - (F·∇)G", True, "∇×(F×G) = F(∇·G) - G(∇·F) + (G·∇)F - (F·∇)G",
     "Four terms: two divergences and two directional derivatives.",
     "curl(cross(F, G))", "vadd(vsub(vscale(div(G), F), vscale(div(F), G)), vsub(adv(G, F), adv(F, G)))"),
    ("∇×(F×G)", "F(∇·G) - G(∇·F)", False, "∇×(F×G) = F(∇·G) - G(∇·F) + (G·∇)F - (F·∇)G",
     "The directional-derivative terms (G·∇)F - (F·∇)G are missing (they vanish only for constant fields).",
     "curl(cross(F, G))", "vsub(vscale(div(G), F), vscale(div(F), G))"),
    ("∇(F·G)", "(F·∇)G + (G·∇)F + F×(∇×G) + G×(∇×F)", True, "∇(F·G) = (F·∇)G + (G·∇)F + F×(∇×G) + G×(∇×F)",
     "The gradient of a dot product needs all four terms.",
     "grad(dot(F, G))", "vadd(vadd(adv(F, G), adv(G, F)), vadd(cross(F, curl(G)), cross(G, curl(F))))"),
    ("∇(F·G)", "(∇F)·G + F·(∇G)", False, "∇(F·G) = (F·∇)G + (G·∇)F + F×(∇×G) + G×(∇×F)",
     "There's no simple product rule here; the correct form has four terms (with curls).", None, None),
    ("F×G", "-G×F", True, "F×G = -G×F", "The cross product is anti-commutative.", "cross(F, G)", "vscale(-1, cross(G, F))"),
    ("F×G", "G×F", False, "F×G = -G×F", "Swapping the order flips the sign.", "cross(F, G)", "cross(G, F)"),
    ("F·(G×H)", "G·(H×F)", True, "F·(G×H) = G·(H×F) = H·(F×G)", "The scalar triple product is unchanged by cyclic shifts.",
     "dot(F, cross(G, H))", "dot(G, cross(H, F))"),
    ("F·(G×H)", "G·(F×H)", False, "F·(G×H) = G·(H×F)", "That swaps two vectors (not a cyclic shift), which flips the sign.",
     "dot(F, cross(G, H))", "dot(G, cross(F, H))"),
    ("F×(G×H)", "G(F·H) - H(F·G)", True, "F×(G×H) = G(F·H) - H(F·G)", "BAC - CAB.",
     "cross(F, cross(G, H))", "vsub(vscale(dot(F, H), G), vscale(dot(F, G), H))"),
    ("F×(G×H)", "(F×G)×H", False, "F×(G×H) = G(F·H) - H(F·G)", "The cross product isn't associative.",
     "cross(F, cross(G, H))", "cross(cross(F, G), H)"),
    ("F×(G×H)", "G(F·H) + H(F·G)", False, "F×(G×H) = G(F·H) - H(F·G)", "BAC minus CAB.",
     "cross(F, cross(G, H))", "vadd(vscale(dot(F, H), G), vscale(dot(F, G), H))"),
    ("∇×(F + G)", "∇×F + ∇×G", True, "∇×(F + G) = ∇×F + ∇×G", "Curl (like div and grad) is linear.",
     "curl(vadd(F, G))", "vadd(curl(F), curl(G))"),
]

YES = {"yes", "y", "true", "t", "equal", "same"}
NO = {"no", "n", "false", "f", "not equal", "different"}


def identity_question():
    lhs, rhs, true, identity, why, *_ = random.choice(CLAIMS)
    prompt = (f"For every smooth f, g (scalar fields) and F, G, H (vector fields), is\n  {lhs} = {rhs} ?\n"
              "(yes or no)\n= ?: ")

    def grade(response):
        answer = response.strip().lower().rstrip(".!")
        if answer not in YES | NO:
            return RETRY, "Answer yes or no."
        right = (answer in YES) == true
        verdict = "Correct!" if right else f"Incorrect: the answer is {'yes' if true else 'no'}."
        return (CORRECT if right else INCORRECT), f"{verdict} {identity}\n{why}"

    return Question(prompt, grade, "Check the Identities section in the side panel.")
