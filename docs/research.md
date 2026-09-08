# Research protocol and limits

## The question

Can a stable, learnable presentation language help a person retain more from a single reading? The long-term target is one-pass whole-book recall. This repository does not establish that result.

The implementation separates population-level response prediction from the designed intervention. Cortical predictions do not reveal the best color, typeface or sound. The semantic codebook is a designed alternative to the TRIBE-based views, not a claim that MiniLM measures a brain.

## Source fidelity

UTF-8 TXT/Markdown, DRM-free EPUB and text-layer PDF are supported. Uploads are bounded at 8 MiB and one million extracted characters, with bounded archive expansion and isolated PDF parsing. Extracted canonical text has source offsets. Original PDF layout, graphics, tables as images and some EPUB structures may be excluded; warnings surface those limits. Scans need separate OCR. Exact extracted-text coverage is not a claim to encode every feature of the original book.

## Study structure

- Enroll an unfamiliar source before opening it. At least four linked passages are required.
- Strict one-pass, trained one-pass and assisted tracks remain separate. The trained track includes unrelated cue-recognition exercises; completing those does not prove training efficacy.
- Blocks randomize plain, continuous, spatial and stable conditions.
- Visible reading budgets use 180 words/minute with a ten-second floor. CPU model preparation does not count as exposure.
- Motion and sound are off during controlled trials. Their effects need a separate study.
- Completed exposures remain concealed on reload. Interrupted/reopened passages are not silently treated as clean first exposures for fitting.
- A source receives one selected delayed horizon: 1, 7 or 30 days. Server-side deadlines prevent early assessments. Repeated testing would itself train memory, so it is not folded into strict/trained outcomes.

## Outcomes

Unaided recall, relationships and application responses are locked before cloze cues appear. Exact cloze answers are automatically scored. Understanding, application and unsupported recollections are separately self-rated, not relabeled objective comprehension measurements. Answers are single-use. Export/deletion constraints preserve the active study protocol and source ownership.

## Exploratory personalization

The fitting gate requires at least 80 eligible delayed cloze outcomes, four source books, twelve outcomes per condition and both score classes. This is an engineering floor, not a statistical power calculation. Data are separated by track, horizon and corrected cue grammar. Exact duplicated passages are excluded across book holdouts.

The comparison is semantic-only versus semantic-plus-neural prediction. Seven fixed spatial projections feed the base neural presentation; an additional 32-value ordered-cortical DCT is retained for research features. These projections are not anatomical regions, decoded meanings or established memory predictors. Baseline text models retain their actual lineage rather than being relabeled TRIBE-trained.

Recommendations are gated on held-out predictive gain. Even that gain would not prove a causal memory benefit, and it cannot be generalized to unseen protocols or to motion/audio conditions that were not tested.

## What the software checks do and do not prove

Tests cover parsing, ownership, deadlines, exposure accounting, answer locking, fitting gates, source preservation, error handling, fonts, motion and audio scheduling. Live examples can verify real model execution and actual rendering. None constitutes human evidence for improved retention, clinical synesthesia or recall of an entire book.

A convincing efficacy study still needs suitable participants, a justified sample size, independent scoring where appropriate, prospective analysis choices, relevant baselines and delayed outcomes. The research target is retained rather than quietly replaced by a claim about visual polish.
