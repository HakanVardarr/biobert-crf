#set document(title: "Adding a CRF Layer to BioBERT for Disease Name Recognition",
  author: ("Bilgisu Cempel", "Beyza Yüz", "Hakan Vardar", "Eren Köse", "Mert Şensoy"))
#set page(paper: "a4", margin: (x: 2.5cm, y: 2.5cm), numbering: "1")
#set text(font: "Libertinus Serif", size: 11pt, lang: "en")
#set par(justify: true, leading: 0.62em, first-line-indent: 1.2em, spacing: 0.62em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): set text(size: 14pt)
#show heading.where(level: 2): set text(size: 11.5pt)
#show heading: set block(above: 1.5em, below: 0.8em, sticky: true)
#set math.equation(numbering: "(1)")
#show math.equation.where(block: true): set block(above: 1em, below: 1em)
#set figure(gap: 0.9em)
#show figure: set block(above: 1.6em, below: 1.6em)
#show figure.where(kind: table): set figure.caption(position: top)
#show figure.caption: it => block(width: 92%, align(left, text(size: 10pt)[*#it.supplement #context it.counter.display(it.numbering).* #it.body]))
#show raw.where(block: true): it => block(width: 100%, inset: (y: 8pt), stroke: (y: 0.5pt + luma(150)), text(size: 9pt, it))
#set table(stroke: none, inset: (x: 7pt, y: 4.5pt))
#set list(indent: 0.8em, spacing: 0.7em)
#set enum(indent: 0.8em, spacing: 0.7em)
#show list: set block(above: 0.9em, below: 0.9em)
#show enum: set block(above: 0.9em, below: 0.9em)
#show table: set par(justify: false)
#show table: set text(hyphenate: false)

// ---------- Results, read from the experiment ----------
#let data = json("summary.json")
#let models = ("BERT", "BioBERT", "BioBERT + rule only", "BioBERT+CRF")
#let shown = ("BERT": "BERT", "BioBERT": "BioBERT", "BioBERT + rule only": "BioBERT + rule only", "BioBERT+CRF": "BioBERT + CRF")
#let color = ("BERT": rgb("#257de0"), "BioBERT": rgb("#f47230"), "BioBERT+CRF": rgb("#00b894"), "BioBERT + rule only": rgb("#f2a600"))
#let mean(v) = v.sum() / v.len()
#let sd(v) = calc.sqrt(v.map(x => calc.pow(x - mean(v), 2)).sum() / (v.len() - 1))
#let fix(x, n) = {
  let s = str(calc.round(calc.abs(x), digits: n))
  if n > 0 and not s.contains(".") { s += "." }
  if n > 0 { let d = s.split(".").at(1).len(); s += "0" * (n - d) }
  if x < 0 { "−" + s } else { s }
}
#let pm(v) = [#fix(mean(v), 2) ± #fix(sd(v), 2)]
#let rule-top = table.hline(stroke: 1pt)
#let rule-mid = table.hline(stroke: 0.5pt)
#let hl(body) = highlight(fill: rgb("#ffe08a"), extent: 1pt, body)

// ---------- Title ----------
#align(center)[
  #text(size: 19pt, weight: "bold")[Adding a CRF Layer to BioBERT \ for Disease Name Recognition]
  #v(0.6em)
  #text(size: 12pt)[Bilgisu Cempel, Beyza Yüz, Hakan Vardar, Eren Köse, Mert Şensoy]
  #v(0.1em)
  Artificial Intelligence in Healthcare, Final Project Report \
  December 2026
]
#v(1em)
#pad(x: 1.2cm)[
  #set par(first-line-indent: 0em)
  #align(center)[*Abstract*]
  #v(0.2em)
  BioBERT adapts the BERT language model to medical text by continuing its pretraining on biomedical articles. We reproduce its disease name recognition experiment on the NCBI-Disease corpus. Over three training runs, BioBERT reaches an F1 score of 88.45, against 85.61 for BERT, which confirms the main claim of the paper. An analysis of the errors shows that BioBERT sometimes splits disease names or produces label sequences that cannot exist, because it labels each word independently. We add a conditional random field (CRF), which labels the whole sentence together. It removes all invalid sequences, reduces false alarms by 22% and gives a mean F1 of 88.96. The gain is small and not consistent across runs, and it comes with a slightly lower recall. More than half of it can be obtained without training a CRF, by forbidding invalid sequences at prediction time.
]
#v(0.6em)

= Introduction

Most medical knowledge is written as free text. Before a computer can search it, link it or build a database from it, it has to find the medical concepts in it. This task is called _named entity recognition_ (NER). In this project the concepts are disease names: given a sentence from a medical abstract, the system must mark every disease that is mentioned.

Our project is based on BioBERT @lee2020biobert, a version of BERT @devlin2019bert trained on medical text. We did three things:

+ We fine-tuned BERT and BioBERT on the NCBI-Disease corpus and compared our scores with the paper.
+ We examined the errors of BioBERT and found a weakness in how it chooses labels.
+ We added a CRF layer to address it, and measured the effect over three training runs.

Sections 2 and 3 explain BERT and BioBERT. Section 4 describes the errors we found, Section 5 the CRF and Section 6 our training procedure. Sections 7 and 8 present and discuss the results.

= BERT

BERT stands for _Bidirectional Encoder Representations from Transformers_ @devlin2019bert. It is a neural network that turns a text into vectors, one for each piece of the text. The vector of a word depends on the whole sentence, both to its left and to its right. The word "cold" therefore gets different vectors in "the patient caught a cold" and in "the patient's hands are cold".

*Architecture.* We use BERT-Base, which has 12 transformer layers, 768-dimensional vectors and about 110 million parameters. Each layer uses _self-attention_: every word compares itself with all other words in the sentence and collects information from the relevant ones.

*Input.* BERT does not read whole words. Its WordPiece tokenizer splits rare words into smaller pieces from a fixed vocabulary of 28,996 entries. "Cancer" is one piece, but "polyposis" becomes `p ##oly ##po ##sis`.

*Two training stages.* BERT is first _pretrained_ on unlabelled text. Some words are hidden, and the model learns to guess them from the context. This teaches it general language and needs no human labels. It is then _fine-tuned_: a small output layer is added for one specific task, and the whole network is trained further on a small labelled dataset.

BERT was pretrained on English Wikipedia (2.5 billion words) and BooksCorpus (0.8 billion words). Medical terms are rare in such text, which limits BERT on medical tasks.

= BioBERT

BioBERT @lee2020biobert keeps the architecture of BERT and changes only what the model reads. It starts from the pretrained weights of BERT and continues the pretraining on biomedical text. The authors used PubMed abstracts (4.5 billion words) and full-text articles from PubMed Central (13.5 billion words). We use BioBERT v1.1, which was trained on the PubMed abstracts for one million steps. This took about 23 days on eight V100 GPUs.

#figure(
  {
    let b(t, s, c: luma(245)) = box(width: 4.1cm, inset: 7pt, stroke: 0.6pt + luma(110), fill: c, align(center, [*#t* \ #text(size: 9pt, s)]))
    let arrow = box(width: 0.95cm, align(center, sym.arrow.r))
    grid(columns: 5, align: horizon + center,
      b("BERT", [Wikipedia and books]), arrow,
      b("BioBERT", [\+ PubMed abstracts]), arrow,
      b("Our models", [\+ labelled disease names]))
  },
  caption: [The three training stages. The first two are pretraining on unlabelled text and were done by the authors of BERT and BioBERT. We did the last one, fine-tuning.],
) <stages>

BioBERT was tested on 15 datasets in three tasks: NER, relation extraction and question answering. On average it improved the previous best results by 0.62 points in F1 for NER, 2.80 points in F1 for relation extraction and 12.24 points in mean reciprocal rank for question answering. On NCBI-Disease, the dataset we use, F1 rose from 85.63 with BERT to 89.71 with BioBERT v1.1.

*How BioBERT finds disease names.* Every word receives one of three labels:

- *B* (begin): the first word of a disease name
- *I* (inside): a following word of the same name
- *O* (outside): not part of a disease name

A single linear layer on top of the network gives a score to each label, and the label with the highest score is chosen for each word separately.

*Limitations.* Two design choices matter for our work. First, BioBERT keeps the general vocabulary of BERT, so many medical terms are split into pieces with little meaning of their own. Second, the label of a word does not depend on the labels chosen for its neighbours. The next section shows what this causes in practice.

= Errors found in our tests <errors>

As a first experiment, we fine-tuned BERT and BioBERT once (seed 42) with the settings of @training. BERT reached a test F1 of 85.47 and BioBERT 88.27. We then compared every prediction of BioBERT with the correct answer. BioBERT found 862 of the 960 disease names in the test set exactly and got 98 wrong. It also marked 58 pieces of text that do not touch any disease name (false alarms). @examples shows typical cases.

#figure(placement: auto, 
  table(columns: (auto, auto, 1fr, 1.1fr), align: (left, right, left, left),
    rule-top, table.header([*Error type*], [*Count*], [*Correct*], [*BioBERT*]), rule-mid,
    [Too long], [39], hl[prostate cancer], hl[primary prostate cancer],
    [Missed completely], [35], hl[SCA1], [SCA1],
    [Too short], [15], hl[congenital DM], [congenital #hl[DM]],
    [Split in pieces], [9], hl[von Hippel-Lindau (VHL) tumor], [#hl[von Hippel-Lindau] (#hl[VHL) tumor]],
    rule-mid,
    [False alarm], [58], [neutrophilic leukocytosis], hl[neutrophilic leukocytosis], rule-top),
  caption: [Errors of BioBERT on the test set in our first experiment, with real examples. Highlighted text is what is marked as a disease. The first four rows add up to the 98 disease names that were not found exactly.],
) <examples>

We noticed three patterns.

*Invalid label sequences.* In 14 places BioBERT predicted an I with no disease name before it. This has no meaning, because a name cannot continue before it has begun. In one sentence, which contains "risk of breast cancer reached", it labelled "breast" as O and "cancer" as I, so the common term "breast cancer" was not found correctly.

*Unseen names.* BioBERT found 94.3% of the test names that also occur in the training data, but only 82.3% of those that do not.

*Abbreviations.* Of the 35 names that were missed completely, 20 are abbreviations such as SCA1, VHL and FAP.

Invalid sequences and split names share one cause: the labels of neighbouring words are chosen without regard to each other. This can be fixed in the model itself, and we chose it as our improvement.

= Our solution: a CRF layer

== What is a CRF?

A _conditional random field_ @lafferty2001crf is a model that labels a whole sequence at once. BioBERT asks "what is the best label for this word?" for each word. A CRF asks "what is the best sequence of labels for this sentence?".

CRF layers were standard in NER systems before BERT @lample2016ner and have also been combined with BERT @souza2019bertcrf. The technique is therefore not new. Our contribution is to add it to the BioBERT model of the paper and to measure what it changes.

== A small example

@crfexample shows made-up scores for "clonal malignancy", which is one disease name. The correct labels are B, I.

#figure(
  table(columns: 6, align: (left, right, right, right, center, center),
    rule-top, table.header([*Word*], [*O*], [*B*], [*I*], [*Word by word*], [*With CRF*]), rule-mid,
    [clonal], [2.1], [2.0], [0.0], [O], [*B*],
    [malignancy], [0.0], [1.0], [3.0], [I], [*I*], rule-top),
  caption: [Label scores for a two-word example (made-up numbers).],
) <crfexample>

Word by word, the highest scores give O, I. This is invalid. The CRF compares complete sequences: O, I has the highest total (2.1 + 3.0 = 5.1) but is forbidden, so B, I wins (2.0 + 3.0 = 5.0). The model was unsure about "clonal", and the next word settles it.

== Formal definition

Let $x$ be a sentence of $n$ words and $y = (y_1, ..., y_n)$ a sequence of labels. BioBERT gives a score $P_(t,k)$ to label $k$ of word $t$. The CRF adds a learned score $A_(j,k)$ for label $k$ following label $j$, and scores $a_k$ and $b_k$ for starting and ending with label $k$. The score of a sequence is

$ s(x, y) = a_(y_1) + sum_(t=1)^n P_(t, y_t) + sum_(t=2)^n A_(y_(t-1), y_t) + b_(y_n) . $ <score>

The probability of a sequence compares its score with those of all possible sequences $y'$:

$ p(y | x) = exp(s(x, y)) / (sum_(y') exp(s(x, y'))) . $ <prob>

*Training* maximizes $log p(y | x)$ for the correct labels. The sum in @prob has $3^n$ terms, more than 3 billion for a sentence of 20 words. The _forward algorithm_ computes it in $n$ short steps:

$ alpha_t (k) = P_(t,k) + log sum_j exp(alpha_(t-1) (j) + A_(j,k)) . $ <forward>

*Prediction* searches for the sequence with the highest score. The _Viterbi algorithm_ uses the same steps with a maximum in place of the sum, and remembers which label gave each maximum.

*Hard rule.* We also forbid the transition from O to I and starting a sentence with I, by giving them a score of −10,000. Invalid sequences can then never be chosen.

== Implementation

We wrote the CRF ourselves in PyTorch. It adds only 15 parameters to the 108 million of BioBERT. The central part of the prediction step is short:

```python
def decode(self, scores):                       # scores: one row per word
    trans = self.transitions + self.rule        # learned scores + hard rule
    best, came_from = self.start + self.start_rule + scores[0], []
    for t in range(1, len(scores)):
        best, previous = (best.unsqueeze(1) + trans).max(0)
        best = best + scores[t]
        came_from.append(previous)
    path = [int((best + self.end).argmax())]    # best last label
    for previous in reversed(came_from):        # walk back to the start
        path.append(int(previous[path[-1]]))
    return path[::-1]
```

To check the code, we compared it on short random sentences with a slow version that lists every possible sequence. The loss and the predicted labels were the same.

= Fine-tuning procedure <training>

*Data.* The NCBI-Disease corpus @dogan2014ncbi contains 793 PubMed abstracts in which experts marked the disease names. We use its standard split (@corpus) in the version with one word and one label per line.

#figure(
  table(columns: 3, align: (left, right, right), column-gutter: 1em,
    rule-top, table.header([*Part*], [*Sentences*], [*Disease names*]), rule-mid,
    [Training], [5,432], [5,145], [Development], [923], [787], [Test], [940], [960], rule-top),
  caption: [The NCBI-Disease corpus.],
) <corpus>

*Labels and word pieces.* The labels belong to words, but BioBERT reads word pieces. We give the label of a word to its first piece and ignore the other pieces, both in the loss and in the predictions. The CRF therefore sees one row of scores per word.

*Training.* All weights of the network are updated, not only the new layers. @settings lists the settings. They are the same for all models, so that a difference in the scores can be attributed to the model. The learning rate and the batch size are within the ranges given in the BioBERT paper. The CRF starts from zero and gets a higher learning rate.

#figure(
  table(columns: 2, align: left, column-gutter: 1em,
    rule-top, table.header([*Setting*], [*Value*]), rule-mid,
    [Pretrained models], [BERT-Base cased; BioBERT-Base cased v1.1],
    [Epochs], [10],
    [Batch size], [16 sentences],
    [Learning rate], [$3 times 10^(-5)$ for the network, $5 times 10^(-3)$ for the CRF],
    [Schedule], [linear warm-up over the first 10% of the steps, then linear decay],
    [Optimizer], [AdamW, weight decay 0.01, gradient clipping at 1.0],
    [Maximum length], [256 word pieces],
    [Random seeds], [42, 43, 44], rule-top),
  caption: [Fine-tuning settings.],
) <settings>

*Model selection.* After each epoch we measure F1 on the development set and keep the best epoch. The test set plays no part in this choice.

*Models.* We compare four systems:

- *BERT* and *BioBERT*, as in the paper
- *BioBERT + CRF*, our improvement, trained from the start with the CRF
- *BioBERT + rule only*, the trained BioBERT with the hard rule applied when predicting, and no further training. It shows how much of the gain comes from the rule alone.

*Evaluation.* A predicted name counts as correct only if both its first and its last word are correct. Precision is the share of predicted names that are correct, recall is the share of true names that are found, and F1 is their harmonic mean.

*Hardware.* We trained on the GPU of a MacBook Pro with Apple Silicon. One epoch took about 85 seconds, and one model about 14 minutes.

= Results

== Overall scores

@main gives the test scores. Our BERT result matches the paper. BioBERT is better than BERT with every seed, by 2.8 points on average, so we can confirm the main claim of the paper. Our BioBERT score is 1.3 points below the published one. One possible reason is the length of training: the authors report that NER needed more than 20 epochs to reach the best score, and we trained for 10.

#figure(
  table(columns: 5, align: (left, center, center, center, center),
    rule-top, table.header([*Model*], [*Precision*], [*Recall*], [*F1*], [*F1 in the paper*]), rule-mid,
    ..models.map(m => {
      let cells = ("precision", "recall", "f1").map(k => {
        let best = calc.max(..models.map(o => mean(data.test.at(o).at(k))))
        let c = pm(data.test.at(m).at(k))
        if mean(data.test.at(m).at(k)) == best { strong(c) } else { c }
      })
      (shown.at(m), ..cells, if m in data.paper_f1 { fix(data.paper_f1.at(m), 2) } else [–])
    }).flatten(), rule-top),
  caption: [Test scores in percent, mean ± standard deviation over three seeds. The best mean in each column is in bold.],
) <main>

The CRF has the highest mean F1. It raises precision by 1.6 points and lowers recall by 0.7 points, which gives a gain of 0.5 points in F1. @seeds and @dots show that this gain depends on the seed: it is clear for seed 42, slightly negative for seed 43 and close to zero for seed 44.

#figure(placement: auto, 
  table(columns: 5, align: (left, center, center, center, center), column-gutter: 0.6em,
    rule-top, table.header([*Model*], ..data.seeds.map(s => [*Seed #s*]), [*Mean*]), rule-mid,
    ..models.map(m => (shown.at(m), ..data.test.at(m).f1.map(v => fix(v, 2)), fix(mean(data.test.at(m).f1), 2))).flatten(),
    rule-mid, [CRF minus BioBERT],
    ..range(3).map(i => { let d = data.test.at("BioBERT+CRF").f1.at(i) - data.test.BioBERT.f1.at(i); [#if d > 0 [+]#fix(d, 2)] }),
    [+#fix(mean(data.test.at("BioBERT+CRF").f1) - mean(data.test.BioBERT.f1), 2)], rule-top),
  caption: [Test F1 for each seed.],
) <seeds>

#let dot-chart = {
  let (W, left, row, lo, hi) = (15.2, 3.9, 1.15, 84.5, 90.5)
  let H = models.len() * row + 1.1
  let x(v) = left + (v - lo) / (hi - lo) * (W - left - 0.3)
  box(width: W * 1cm, height: H * 1cm, {
    set text(size: 9.5pt); set par(first-line-indent: 0em)
    for v in range(85, 91) {
      place(dx: x(v) * 1cm, line(start: (0cm, 0cm), end: (0cm, (H - 1.1) * 1cm), stroke: 0.5pt + luma(220)))
      place(dx: (x(v) - 0.5) * 1cm, dy: (H - 1.0) * 1cm, box(width: 1cm, align(center, text(fill: luma(90))[#v])))
    }
    place(dx: left * 1cm, dy: (H - 0.5) * 1cm, box(width: (W - left - 0.3) * 1cm, align(center, text(fill: luma(90))[Test F1 (%)])))
    for (i, m) in models.enumerate() {
      let y = i * row + 0.72
      let v = data.test.at(m).f1
      place(dy: (y - 0.2) * 1cm, box(width: (left - 0.3) * 1cm, height: 0.4cm, align(right + horizon, shown.at(m))))
      place(dx: x(mean(v)) * 1cm, dy: (y - 0.25) * 1cm, line(end: (0cm, 0.5cm), stroke: 1.3pt))
      place(dx: (x(mean(v)) - 0.6) * 1cm, dy: (y - 0.62) * 1cm, box(width: 1.2cm, align(center, strong(fix(mean(v), 2)))))
      for q in v { place(dx: (x(q) - 0.12) * 1cm, dy: (y - 0.12) * 1cm, circle(radius: 0.12cm, fill: color.at(m), stroke: 0.8pt + white)) }
      if m in data.paper_f1 {
        place(dx: (x(data.paper_f1.at(m)) - 0.14) * 1cm, dy: (y - 0.14) * 1cm, polygon(stroke: 1pt, (0.14cm, 0cm), (0.28cm, 0.14cm), (0.14cm, 0.28cm), (0cm, 0.14cm)))
      }
    }
  })
}
#figure(placement: auto, dot-chart, caption: [Test F1 of each seed (dots), our mean (vertical line) and the score in the paper (diamond).]) <dots>

== Training behaviour

@curves shows the development F1 during training. The order of the models is the same at every epoch: BioBERT + CRF, then BioBERT, then BERT. With the CRF, the model reaches a high score earlier and varies less between seeds. If we take the best epoch of each run, the CRF is ahead of BioBERT with all three seeds, by 1.1 points on average (87.99 against 86.91). The advantage on the development set is thus clearer than on the test set.

#let curve-names = ("BERT", "BioBERT", "BioBERT+CRF")
#let legend(names) = {
  set text(size: 9.5pt)
  names.map(n => [#box(width: 0.28cm, height: 0.28cm, baseline: 0.03cm, fill: color.at(n)) #shown.at(n)]).join(h(1.4em))
}
#let curve-chart = {
  let (W, H, left, bottom, lo, hi) = (14, 6.6, 1.1, 1.1, 76, 90)
  let x(e) = left + (e - 1) / 9 * (W - left - 0.4)
  let y(v) = (hi - v) / (hi - lo) * (H - bottom)
  let at(n, e) = data.dev_f1.at(n).map(r => r.at(e - 1))
  let epochs = range(1, 11)
  box(width: W * 1cm, height: H * 1cm, {
    set text(size: 9.5pt); set par(first-line-indent: 0em)
    for v in range(lo, hi + 1, step: 2) {
      place(dx: left * 1cm, dy: y(v) * 1cm, line(length: (W - left - 0.4) * 1cm, stroke: 0.5pt + luma(220)))
      place(dy: (y(v) - 0.2) * 1cm, box(width: (left - 0.2) * 1cm, height: 0.4cm, align(right + horizon, text(fill: luma(90))[#v])))
    }
    for e in epochs { place(dx: (x(e) - 0.4) * 1cm, dy: (H - bottom + 0.12) * 1cm, box(width: 0.8cm, align(center, text(fill: luma(90))[#e]))) }
    place(dx: left * 1cm, dy: (H - 0.45) * 1cm, box(width: (W - left - 0.4) * 1cm, align(center, text(fill: luma(90))[Epoch])))
    for n in curve-names {
      let up = epochs.map(e => (x(e) * 1cm, y(calc.max(..at(n, e))) * 1cm))
      let down = epochs.rev().map(e => (x(e) * 1cm, y(calc.min(..at(n, e))) * 1cm))
      place(polygon(fill: color.at(n).transparentize(86%), ..up, ..down))
    }
    for n in curve-names { for e in range(1, 10) {
      place(line(start: (x(e) * 1cm, y(mean(at(n, e))) * 1cm), end: (x(e + 1) * 1cm, y(mean(at(n, e + 1))) * 1cm), stroke: (paint: color.at(n), thickness: 1.6pt, cap: "round")))
    } }
  })
}
#figure(placement: auto, [#legend(curve-names) #v(0.1em) #curve-chart], caption: [Development F1 (%) after each epoch, mean over three seeds. The shaded areas show the range between the lowest and the highest seed.]) <curves>

== Error analysis

@errorchart compares the errors of the two BioBERT models. The CRF does what it was designed for: invalid labels disappear (from 17.0 to 0 per run) and split names drop by half (from 9.7 to 4.7). False alarms also fall, from 61.7 to 48.0. In return, more names are missed completely (33.0 instead of 27.0), and other boundary errors rise from 54.3 to 59.7. The model has become more cautious.

#let error-keys = ("false alarm", "other wrong boundary", "missed completely", "split in pieces", "I without B")
#let error-names = ("False alarm", "Other wrong boundary", "Missed completely", "Split in pieces", "Invalid label")
#let pair = ("BioBERT", "BioBERT+CRF")
#let error-chart = {
  let (W, left, row) = (14, 3.9, 1.05)
  let top = calc.max(..pair.map(n => error-keys.map(k => data.errors.at(n).at(k))).flatten())
  box(width: W * 1cm, height: error-keys.len() * row * 1cm, {
    set text(size: 9.5pt); set par(first-line-indent: 0em)
    for (i, k) in error-keys.enumerate() {
      place(dy: i * row * 1cm, box(width: (left - 0.25) * 1cm, height: 0.8cm, align(right + horizon, error-names.at(i))))
      for (j, n) in pair.enumerate() {
        let v = data.errors.at(n).at(k)
        let w = v / top * (W - left - 1.2)
        place(dx: left * 1cm, dy: (i * row + j * 0.42) * 1cm, rect(width: w * 1cm, height: 0.37cm, fill: color.at(n)))
        place(dx: (left + w + 0.15) * 1cm, dy: (i * row + j * 0.42) * 1cm, box(height: 0.37cm, align(horizon, fix(v, 1))))
      }
    }
    place(dx: left * 1cm, line(end: (0cm, (error-keys.len() * row - 0.2) * 1cm), stroke: 0.6pt + luma(110)))
  })
}
#figure(placement: auto, [#legend(pair) #v(0.3em) #error-chart], caption: [Errors on the test set, average per run. "Invalid label" counts I labels with no name before them and can overlap with the other types.]) <errorchart>

@unseen shows recall for names that do and do not occur in the training data. Medical pretraining helps most with new names, where BioBERT is 5.3 points better than BERT. The CRF does not help with them.

#figure(placement: auto, 
  table(columns: 3, align: (left, center, center), column-gutter: 1em,
    rule-top, table.header([*Model*], [*Seen in training*], [*Not seen in training*]), rule-mid,
    ..models.map(m => (shown.at(m), fix(data.errors.at(m).at("recall, names seen in training (%)"), 1), fix(data.errors.at(m).at("recall, names unseen in training (%)"), 1))).flatten(), rule-top),
  caption: [Recall (%) on test names that occur in the training data and on those that do not, average over three seeds.],
) <unseen>

= Discussion

*Is the CRF an improvement?* It gives a guarantee: the output is always a valid label sequence. It also makes the model more precise. For F1 the evidence is weaker. A mean gain of 0.5 points that is positive in two of three runs could be partly chance, and three runs are too few to decide. In our first experiment with seed 42 the gain was 1.5 points. Had we stopped there, we would have overstated the effect.

*Where does the gain come from?* The rule alone gives 0.3 of the 0.5 points, without any training. The transition scores that the CRF learned are very small: in the seed 42 model, the largest is 0.07 in size, while the forbidden transitions have a score of −10,000. The CRF has therefore hardly learned which labels tend to follow each other. The remaining gain more likely comes from training on whole sentences. A probable explanation for the small scores is that BioBERT already sees the full context of each word, so little is left for the transitions to add.

*Is it useful in practice?* This depends on the application. Fewer false alarms are helpful when people check the results by hand. If no disease may be missed, for example when screening articles for a review, the lower recall is a disadvantage.

*Limitations.*

- We used one corpus, three seeds and 10 epochs. The results may differ on other data or with longer training.
- We chose the CRF after looking at errors on the test set. The development set would have been the cleaner choice, and our test scores may be slightly optimistic for this reason.
- The learning rate of the CRF was set once and not tuned.
- The corpus contains article abstracts. The results do not carry over directly to clinical notes, which are written very differently.

*Future work.* The largest remaining problem is names that do not occur in the training data. A vocabulary built from medical text, more varied training examples or a dictionary of disease abbreviations could help there more than a better output layer.

= Conclusion

We reproduced the disease recognition experiment of BioBERT and confirmed that pretraining on medical text helps: F1 rises from 85.61 with BERT to 88.45 with BioBERT. Our error analysis showed that BioBERT can produce invalid label sequences because it labels each word on its own. A CRF layer removes them, reduces false alarms by 22% and reaches a mean F1 of 88.96. The gain in F1 is small and varies between runs, and simply forbidding invalid sequences gives more than half of it at no training cost. The error analysis also shows where a larger gain is possible, which is in recognizing disease names that the model has never seen.

#bibliography("refs.bib", title: "References", style: "ieee")
