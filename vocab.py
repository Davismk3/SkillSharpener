"""Vocab mode: flashcards, not questions. The front shows a word; flip it for the definition and an example.
Cards are dealt from a shuffled deck, so every word comes up once before any repeats. Nothing is scored.

Words lean niche, analytical and philosophical."""
import random

from question import DONE, Question, ask_in_terminal

# (word, part of speech, definition, example)
WORDS = [
    # ----- the ones asked for -----
    ("concretize", "verb", "To make an abstract idea concrete: give it a specific, tangible or practical form.",
     "The prototype concretized months of whiteboard talk about what the tool should feel like."),
    ("cogent", "adjective", "Clear, logical and convincing; compelling because of its reasoning rather than "
     "its force.", "She made a cogent case that the bug was in the cache, not the network."),
    ("ontology", "noun", "The branch of metaphysics that studies what exists and what kinds of things there "
     "are; also, a formal scheme of the entities in a domain and how they relate.",
     "Is a hole a thing in its own right? Questions like that are ontology."),
    ("epistemology", "noun", "The theory of knowledge: what knowledge is, how it is justified, and where belief "
     "ends and knowledge begins.", "Whether a lucky guess can count as knowing is a classic problem in epistemology."),
    ("tektology", "noun", "Alexander Bogdanov's \"universal organizational science\" (1912-1917): the study of "
     "how any system, physical, biological or social, is organized, treated as one general science; a forerunner "
     "of systems theory and cybernetics.",
     "Bogdanov's tektology described feedback-like regulation decades before Wiener named cybernetics."),

    # ----- metaphysics and mind -----
    ("reify", "verb", "To treat an abstraction as if it were a concrete, real thing.",
     "Talking about \"the market\" deciding things reifies millions of separate choices."),
    ("hypostatize", "verb", "To treat a concept or quality as a self-standing substance or entity.",
     "To say that \"Progress demands sacrifice\" is to hypostatize progress into an agent."),
    ("teleology", "noun", "Explanation by purpose or end goal: the view that things are best explained by what "
     "they are for.", "\"Eyes exist in order to see\" is a teleological explanation; evolution offers a causal one."),
    ("entelechy", "noun", "In Aristotle, the realization of a thing's potential; the condition of a thing whose "
     "essence is fully actualized.", "For Aristotle, the oak is the entelechy of the acorn."),
    ("haecceity", "noun", "\"Thisness\": the property that makes an individual thing this particular thing and "
     "not another of the same kind.", "Two identical coins share every quality but their haecceity."),
    ("quiddity", "noun", "\"Whatness\": the essence of a thing, what makes it the kind of thing it is; also, a "
     "quibble or trifling point.", "The quiddity of a triangle is to be a three-sided plane figure."),
    ("noumenon", "noun", "In Kant, a thing as it is in itself, independent of how it appears to the senses; "
     "contrasted with phenomenon.", "Kant held that we know phenomena, never the noumenon behind them."),
    ("mereology", "noun", "The formal study of parts and wholes and the relations between them.",
     "Whether a scattered fleet of ships is one object is a question for mereology."),
    ("supervenience", "noun", "A dependence relation: A supervenes on B when there can be no change in A without "
     "a change in B.", "Many hold that the mental supervenes on the physical: no two brains alike could differ in mind."),
    ("emergence", "noun", "The appearance of properties in a whole that its parts lack and that are not obvious "
     "from the parts alone.", "Traffic jams show emergence: no single car contains the wave that travels backward."),
    ("epiphenomenon", "noun", "A by-product that accompanies a process but has no causal effect on it.",
     "Some argue that consciousness is an epiphenomenon, like the whistle of a steam train."),
    ("qualia", "noun (plural)", "The subjective, felt qualities of experience: what it is like to see red or "
     "taste coffee.", "A complete physical account of color vision might still leave out the qualia."),
    ("intentionality", "noun", "In philosophy of mind, the \"aboutness\" of mental states: their being directed at "
     "or representing something.", "A belief that it will rain has intentionality: it is about the weather."),
    ("immanent", "adjective", "Existing or operating within something, rather than from outside it; opposite of "
     "transcendent.", "Spinoza's God is immanent: not a creator outside nature but nature itself."),
    ("transcendental", "adjective", "In Kant, concerning the conditions that make experience possible at all, "
     "rather than the objects of experience.", "Space and time, for Kant, are transcendental forms of intuition."),
    ("monism", "noun", "The view that reality is ultimately one kind of thing (or one thing).",
     "Physicalist monism holds that minds are made of the same stuff as everything else."),
    ("panpsychism", "noun", "The view that mind or experience is a fundamental and widespread feature of reality.",
     "Panpsychism tries to dissolve the hard problem by putting experience into matter from the start."),
    ("solipsism", "noun", "The view that only one's own mind is sure to exist.",
     "Solipsism is hard to refute and impossible to live by."),
    ("nominalism", "noun", "The view that universals or abstract objects don't really exist; only particular "
     "things do, and general terms are just names.", "A nominalist says there is no \"redness,\" only red things."),
    ("contingent", "adjective", "True or existing, but not necessarily so; it could have been otherwise.",
     "That water boils at 100 °C at sea level is contingent on our physics, not a truth of logic."),
    ("modal", "adjective", "Concerning possibility, necessity and contingency (what could, must or might be).",
     "\"It might have rained\" is a modal claim; \"it rained\" is not."),

    # ----- knowledge, logic, argument -----
    ("a priori", "adjective", "Knowable independently of experience, by reason alone.",
     "That all bachelors are unmarried is known a priori."),
    ("a posteriori", "adjective", "Knowable only through experience or evidence.",
     "That copper conducts electricity is known a posteriori."),
    ("apodictic", "adjective", "Clearly established beyond dispute; necessarily true or demonstrable.",
     "A proof in geometry gives apodictic certainty that a survey never can."),
    ("abduction", "noun", "Inference to the best explanation: reasoning from an observation to the hypothesis that "
     "would best explain it.", "The grass is wet, so it probably rained: abduction, not deduction."),
    ("defeasible", "adjective", "Open to being overturned by further evidence; reasonable but revisable.",
     "\"Birds fly\" is a defeasible rule: penguins defeat it."),
    ("fallibilism", "noun", "The view that any belief, even a well-justified one, could turn out to be wrong.",
     "Fallibilism lets science be confident without claiming to be final."),
    ("falsifiability", "noun", "Popper's criterion: a claim is scientific if some possible observation could "
     "show it false.", "\"Everything happens for a reason\" fails falsifiability: nothing could count against it."),
    ("parsimony", "noun", "In reasoning, preferring explanations that assume the fewest entities or principles; "
     "also, stinginess.", "By parsimony, a loose wire beats a ghost as the explanation for the flickering light."),
    ("tautology", "noun", "A statement true by its form alone, saying nothing about the world; in rhetoric, "
     "needless repetition.", "\"Either it will rain or it won't\" is a tautology."),
    ("non sequitur", "noun", "A conclusion that does not follow from the premises.",
     "\"He's tall, so he'll be a good manager\" is a non sequitur."),
    ("equivocation", "noun", "Using a word in two different senses within one argument, so that it only seems "
     "to work.", "\"A feather is light; what is light cannot be dark; so a feather cannot be dark.\""),
    ("reductio ad absurdum", "noun", "Disproving a claim by showing that it leads to a contradiction or an "
     "absurd result.", "Assume a largest prime exists; the reductio shows another prime beyond it."),
    ("petitio principii", "noun", "Begging the question: assuming in a premise what the argument sets out to "
     "prove.", "\"The book is true because the book says so\" is petitio principii."),
    ("antinomy", "noun", "A contradiction between two conclusions that each seem well argued.",
     "Kant's antinomies argue with equal force that the world has a beginning in time and that it does not."),
    ("aporia", "noun", "An impasse or puzzle in an argument; a state of perplexity with no evident way forward.",
     "Many of Plato's early dialogues end in aporia: no definition of courage survives."),
    ("heuristic", "noun / adjective", "A rule of thumb or method that helps find a solution without "
     "guaranteeing it.", "\"Try the simplest case first\" is a heuristic every problem solver uses."),
    ("prima facie", "adjective / adverb", "At first sight; accepted as true until shown otherwise.",
     "A dated receipt is prima facie evidence that the purchase happened."),
    ("ceteris paribus", "adverb", "All other things being equal.",
     "Ceteris paribus, a higher price lowers demand."),
    ("sui generis", "adjective", "Of its own kind; unique, not fitting any broader category.",
     "Some argue that consciousness is sui generis and won't reduce to anything else."),
    ("sine qua non", "noun", "An essential condition; something without which the thing cannot be.",
     "Reproducibility is the sine qua non of an experimental result."),
    ("desideratum", "noun", "Something needed or wanted (plural: desiderata).",
     "Readability was the first desideratum of the new API."),
    ("entail", "verb", "In logic, to make necessary: A entails B if B must be true whenever A is.",
     "\"All squares are rectangles\" and \"this is a square\" together entail \"this is a rectangle.\""),

    # ----- ethics and value -----
    ("deontology", "noun", "Ethics based on duties and rules: some acts are right or wrong in themselves, "
     "whatever their consequences.", "Kant's ban on lying, even to a murderer at the door, is deontology at its strictest."),
    ("consequentialism", "noun", "The view that the rightness of an act depends only on its consequences.",
     "A consequentialist judges a broken promise by the harm or good it brings."),
    ("axiology", "noun", "The philosophical study of value, including ethics and aesthetics.",
     "Whether beauty is in the object or the viewer is a question of axiology."),
    ("eudaimonia", "noun", "Aristotle's term for the highest human good: flourishing, living and acting well.",
     "For Aristotle, eudaimonia is an activity of the soul in accordance with virtue, not a feeling."),
    ("akrasia", "noun", "Weakness of will: acting against one's own better judgment.",
     "Ordering dessert after deciding not to is a small case of akrasia."),
    ("theodicy", "noun", "An attempt to reconcile the existence of evil with a good and all-powerful God.",
     "Leibniz's theodicy argued this is the best of all possible worlds."),
    ("ressentiment", "noun", "In Nietzsche, a resentment from felt weakness that is turned into a value system "
     "condemning the strong.", "Nietzsche read some moralities as ressentiment dressed up as virtue."),

    # ----- continental, social and critical theory -----
    ("phenomenology", "noun", "The study of the structures of experience as it is lived, from the first-person "
     "point of view (Husserl, Heidegger, Merleau-Ponty).", "Phenomenology asks how a hammer shows up to someone using it."),
    ("hermeneutics", "noun", "The theory and method of interpretation, especially of texts.",
     "Reading a law in light of its history and purpose is an exercise in hermeneutics."),
    ("dialectic", "noun", "A method of reaching truth through opposed positions and their resolution; in Hegel "
     "and Marx, development driven by contradiction.", "The dialectic of master and slave ends with each depending on the other."),
    ("sublate", "verb", "Hegel's Aufheben: to cancel, preserve and lift up at once, as when a contradiction is "
     "resolved at a higher level that keeps what was true in both sides.",
     "The bud is sublated in the blossom: negated, yet preserved in what it becomes."),
    ("praxis", "noun", "Practice as opposed to theory; action informed by theory (especially in Marxist thought).",
     "For Marx, philosophy had interpreted the world; praxis was meant to change it."),
    ("reification", "noun", "In Marxist theory (Lukács), the process by which social relations come to appear as "
     "relations between things.", "Reification lets a price look like a property of an object rather than of labor."),
    ("hegemony", "noun", "Dominance of one group over others; in Gramsci, rule through consent and cultural "
     "common sense rather than force alone.", "Hegemony works best when its assumptions feel like plain common sense."),
    ("episteme", "noun", "Knowledge in the strict sense (Greek); in Foucault, the underlying framework that sets "
     "what can count as knowledge in an era.", "Foucault argued the Renaissance episteme ordered knowledge by resemblance, the Classical one by tables."),
    ("doxa", "noun", "Common belief or opinion, as opposed to knowledge; in Bourdieu, what a society takes for "
     "granted.", "Plato set episteme against doxa: what you can justify against what is merely believed."),
    ("simulacrum", "noun", "A copy or image; in Baudrillard, a copy without an original that comes to stand in "
     "for reality.", "For Baudrillard, the theme-park Main Street is a simulacrum of a town that never was."),
    ("facticity", "noun", "In existentialism, the given facts of one's situation (body, past, place) that one did "
     "not choose.", "Sartre held that we are free, but always free within our facticity."),
    ("weltanschauung", "noun", "A comprehensive worldview; a framework through which a person or culture sees "
     "everything.", "Their quarrel wasn't about facts but about weltanschauung."),
    ("gestalt", "noun", "An organized whole that is perceived as more than the sum of its parts.",
     "Four corners and a few dots, and the gestalt of a face appears."),
    ("liminal", "adjective", "Relating to a threshold or transition; in between two states.",
     "The days between jobs had a liminal quality: no longer one thing, not yet another."),
    ("semiotics", "noun", "The study of signs and symbols and how meaning is made with them.",
     "Semiotics treats a traffic light as a little language of three signs."),
    ("performative", "adjective", "In speech-act theory (Austin), an utterance that does something rather than "
     "describes it.", "\"I promise\" is performative: saying it is making the promise."),
    ("illocutionary", "adjective", "Concerning what a speaker does in saying something (asserting, ordering, "
     "promising), as opposed to the words' literal content.", "\"Can you pass the salt?\" has the illocutionary force of a request."),

    # ----- systems and science -----
    ("cybernetics", "noun", "The study of control and communication in machines and living things, built on "
     "feedback (Wiener, 1948).", "A thermostat is the textbook example of cybernetics: sense, compare, correct."),
    ("autopoiesis", "noun", "Self-production: a system that continually produces and maintains the components "
     "that make it up (Maturana and Varela).", "A cell is autopoietic; a factory, which needs outside workers to rebuild it, is not."),
    ("homeostasis", "noun", "The tendency of a system to maintain internal stability by adjusting to change.",
     "Sweating and shivering are both homeostasis keeping body temperature steady."),
    ("isomorphism", "noun", "A structure-preserving one-to-one correspondence between two systems, so that what "
     "holds in one holds in the other.", "Logic circuits and Boolean algebra are isomorphic, so one can design the other."),
    ("ergodic", "adjective", "Of a system whose long-run time average equals its average across all possible "
     "states.", "Gambling isn't ergodic: the average over many players says little about one player's ruin over time."),
    ("paradigm", "noun", "A model or pattern; in Kuhn, the shared framework of theories, methods and standards in "
     "a science during a given period.", "The shift from Newton to Einstein was, for Kuhn, a change of paradigm."),
    ("incommensurable", "adjective", "Having no common measure; in Kuhn, describes theories so different that they "
     "can't be compared point by point.", "Kuhn argued Ptolemaic and Copernican astronomy were partly incommensurable."),
    ("reductionism", "noun", "Explaining a complex system entirely in terms of its parts or a more basic level.",
     "Reductionism says biology is, in the end, just chemistry."),
    ("holism", "noun", "The view that a system must be understood as a whole, not only through its parts.",
     "Holism argues you can't understand a language from its words one at a time."),
    ("endogenous", "adjective", "Originating from within a system rather than from outside it (exogenous).",
     "In the model, interest rates were endogenous: set by the variables the model itself computed."),
    ("verisimilitude", "noun", "The appearance of being true or real; in philosophy of science, closeness to the "
     "truth.", "Popper sought a way to say one false theory has more verisimilitude than another."),

    # ----- precise words for analysis and argument -----
    ("adumbrate", "verb", "To outline or sketch partially; to foreshadow.",
     "The first chapter adumbrates the argument the book develops later."),
    ("explicate", "verb", "To analyze and develop an idea in detail, making its meaning fully clear.",
     "The seminar spent an hour explicating a single paragraph of Kant."),
    ("conflate", "verb", "To combine two distinct ideas into one, often by mistake.",
     "Don't conflate correlation with causation."),
    ("subsume", "verb", "To include something under a broader category or principle.",
     "Newton's laws subsume both the falling apple and the orbiting moon."),
    ("inhere", "verb", "To exist essentially or permanently within something.",
     "The risk inheres in the design, not in how it's used."),
    ("inchoate", "adjective", "Just begun and not fully formed or developed.",
     "The plan was still inchoate: a direction, not yet a design."),
    ("perspicuous", "adjective", "Clearly expressed and easily understood (of writing or reasoning).",
     "The proof is perspicuous: each step is obvious once stated."),
    ("perspicacious", "adjective", "Having keen insight; quick to notice and understand.",
     "A perspicacious reviewer spotted the flaw in the second lemma."),
    ("abstruse", "adjective", "Difficult to understand; obscure.",
     "The paper's notation made an abstruse result harder still."),
    ("recondite", "adjective", "Little known; dealing with very specialized or obscure knowledge.",
     "He has a recondite expertise in medieval theories of the void."),
    ("tendentious", "adjective", "Promoting a particular point of view, especially a contested one.",
     "The summary was tendentious, quoting only the evidence that fit."),
    ("specious", "adjective", "Seemingly reasonable or plausible, but actually wrong.",
     "The argument is specious: it works only because 'free' means two things in it."),
    ("sophistry", "noun", "Clever but deceptive reasoning intended to mislead.",
     "Proving 1 = 2 by hiding a division by zero is sophistry."),
    ("casuistry", "noun", "Reasoning about cases to resolve moral problems; also, clever but unsound reasoning "
     "about moral questions.", "The memo's casuistry found an exception for every rule."),
    ("lacuna", "noun", "A gap or missing part, especially in a text, argument or body of knowledge.",
     "The theory has a lacuna: it never says how the first cell formed."),
    ("palimpsest", "noun", "A manuscript written over an erased earlier text; anything with layers of history "
     "still visible beneath.", "The old city is a palimpsest of Roman, medieval and modern streets."),
    ("ineffable", "adjective", "Too great or strange to be expressed in words.",
     "Mystics describe the divine as ineffable, then write volumes about it."),
    ("apophatic", "adjective", "Describing something (especially God) only by what it is not.",
     "Apophatic theology says God is not finite, not changeable, not knowable."),
    ("eschatology", "noun", "The part of theology (or theory) concerned with final events and the ultimate "
     "destiny of humanity or the world.", "Marx's classless society has been read as a secular eschatology."),
    ("syncretic", "adjective", "Combining different beliefs, schools or practices into one.",
     "The philosophy was syncretic, borrowing from Stoics and Buddhists alike."),
    ("heterodox", "adjective", "Not conforming to accepted or orthodox standards or beliefs.",
     "Heterodox economists question the assumption of rational agents."),
    ("axiomatic", "adjective", "Self-evident or taken as a starting point without proof; built from axioms.",
     "Euclid's geometry is axiomatic: everything follows from a handful of postulates."),
    ("corollary", "noun", "A proposition that follows directly from one already proved; a natural consequence.",
     "A corollary of the Pythagorean theorem: the diagonal of a unit square is √2 long."),
    ("salient", "adjective", "Most noticeable or important.",
     "The salient fact is that the error appears only on the second run."),
    ("germane", "adjective", "Relevant to the subject under consideration.",
     "Her background in control theory was germane to the robotics problem."),
    ("orthogonal", "adjective", "At right angles; figuratively, independent of or unrelated to another matter.",
     "Whether the code is fast is orthogonal to whether it is correct."),
    ("recursive", "adjective", "Defined in terms of itself; involving repeated application of a rule to its own "
     "results.", "A recursive definition: a list is either empty or an item followed by a list."),
    ("autological", "adjective", "Describing itself: a word that has the property it names.",
     "\"Short\" is autological; \"long\" is not (it's heterological)."),
]


class Deck:
    """Deals every card once (shuffled) before reshuffling."""

    def __init__(self, cards):
        self.cards, self.left = cards, []

    def deal(self):
        if not self.left:
            self.left = random.sample(self.cards, len(self.cards))
        return self.left.pop()


DECK = Deck(WORDS)


def vocab_question():
    word, pos, definition, example = DECK.deal()
    q = Question(f"{word}\n({pos})", lambda _response: (DONE, ""))
    q.flashcard = True
    q.back = f"{definition}\n\nExample: {example}"
    return q


if __name__ == "__main__":
    q = vocab_question()
    print(q.text)
    input("(Enter to flip) ")
    print(q.back)
