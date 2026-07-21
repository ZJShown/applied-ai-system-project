# Model Card: Reliable and Explainable Music Recommender

## System Overview

This project is a deterministic, content-based music recommender rather than a
trained generative model. It retrieves songs from a local CSV catalog and ranks
them using genre, mood, energy, acousticness, and tempo. It also provides score
explanations, normalized match-confidence labels, low-confidence warnings, and
an offline reliability report.

The system is intended as an educational prototype. Its confidence score means
"strength of feature match" and must not be interpreted as the probability that
a listener will like a song.

## Limitations and Biases

### Small and synthetic catalog

The catalog contains only 18 demonstration songs. Many genres and moods have one
or no examples, so a user may receive a weak result simply because the catalog
does not represent their taste. Performance on this dataset does not establish
performance on real music catalogs or real listeners.

### Hand-selected features and weights

The scoring rules encode human assumptions about what makes songs similar.
Genre receives more weight than mood, for example, and the Gaussian similarity
widths determine how much an energy or tempo difference matters. Those choices
may not reflect an individual listener's priorities.

### Exact categorical labels

Genre and mood use exact, case-insensitive matching. Closely related labels such
as `pop` and `indie pop` are treated as different, and a request using an unknown
label receives no categorical points. Music genres are culturally subjective
and overlap in ways this representation cannot capture.

### Human-labeled evaluation data

The relevance sets and expected top songs are created by a human reviewer. The
reported 80% mean Precision@5 therefore measures agreement with those labels,
not universal musical quality. A single reviewer can introduce cultural and
personal taste bias, and the naive first-K baseline is a weak comparison.

### No behavioral learning

The system does not use listening history, skips, likes, or collaborative
patterns. This protects privacy and keeps the behavior explainable, but it also
prevents personalization beyond the fields explicitly provided by the user.

### Uncalibrated confidence

Confidence is the earned score divided by the maximum score available for the
supplied preferences. It is useful for detecting poor feature matches, but it is
not learned from user outcomes and is not statistically calibrated. A 90%
confidence score does not mean there is a 90% chance the user will enjoy a song.

## Potential Misuse and Mitigations

### How the system could be misused

- A platform could secretly change weights to promote sponsored artists while
  presenting the results as personalized recommendations.
- A larger version could collect excessive listening-history data or infer
  sensitive traits from user behavior without meaningful consent.
- Repeatedly favoring already popular genres or artists could reduce exposure
  for less represented creators and reinforce existing popularity bias.
- Confidence labels could be presented as objective predictions of user taste,
  even though they only measure similarity under a hand-written formula.
- The recommender could be repurposed to influence mood or behavior without
  clearly telling users how selections were made.

### Prevention and safeguards

- Keep scoring weights, explanations, and sponsored-content rules visible and
  auditable. Sponsored results should be labeled and excluded from organic
  evaluation metrics.
- Collect only the preferences required for recommendation, obtain consent, and
  avoid collecting or inferring sensitive attributes.
- Provide controls to reset preferences, disable personalization, and request
  diverse or exploratory results.
- Audit recommendation exposure across genres and artists, not only relevance,
  and expand the catalog when low-confidence warnings reveal coverage gaps.
- Describe confidence as a feature-match heuristic and retain the current
  low-confidence warning instead of overstating certainty.
- Use multiple reviewers and, with consent, real listener feedback before
  deploying changes. Keep regression tests and document intentional changes to
  scoring behavior.

The current prototype stores no user accounts or histories and makes no network
requests, which limits immediate privacy risk. Those safeguards would need to be
reconsidered if persistent profiles, external APIs, or behavioral data were
introduced.

## Reliability Testing: What Surprised Me

The most surprising result was that a test could pass even when the original
`Recommender.recommend()` method did not actually rank songs. It returned songs
in input order, but the expected pop song happened to be the first fixture, so
the test created false confidence. I changed the test data so the best match
appears later and verified that the output order genuinely changes.

Another surprise occurred in the "Chill acoustic focus" regression scenario. I
initially expected `Midnight Coding` to rank first, but the implemented formula
selected `Library Rain`. Inspecting the explanation showed that `Library Rain`
was closer to the requested acousticness and tempo, so the failure came from the
human expectation rather than the algorithm. This demonstrated that a failed
test should be investigated before either the code or expected value is changed.

I also learned that a raw score out of 6.0 is misleading when a profile omits
some preferences. Normalizing by all possible fields would penalize a user for
information they never supplied. Confidence is now normalized only by the
signals present in the profile, and automated checks ensure it remains between
0% and 100%.

The final suite contains 50 passing tests. The offline evaluation reports 80%
mean Precision@5 versus 28% for the naive baseline, 84% mean genre diversity,
94.4% catalog coverage, and 100% behavioral and regression pass rates. These
numbers are useful within the project dataset, but the small, human-labeled
evaluation set remains an important limitation.

## Collaboration With AI

I used an AI coding assistant as a collaborator for project planning,
implementation, test design, documentation, and review. I evaluated its
suggestions by inspecting the scoring explanations and running the automated
tests rather than treating its output as automatically correct.

### Helpful AI suggestion

The AI suggested choosing a reliability and testing system instead of adding RAG
or fine-tuning to the small 18-song catalog. This was helpful because the
existing recommender already had deterministic scores that could be measured,
while the available data was too small to make fine-tuning convincing. That
suggestion led to concrete metrics, adversarial cases, regression checks,
confidence warnings, and a baseline comparison that made the extension relevant
to the original project.

### Flawed or incorrect AI suggestion

The AI initially assigned `Midnight Coding` as the expected top result for the
"Chill acoustic focus" regression case. The test failed because `Library Rain`
actually scored higher under the documented formula. After reviewing the
feature-level explanation, I corrected the expected label to `Library Rain`.
This was a useful reminder that AI-generated labels can contain plausible but
incorrect assumptions and must be verified against both the implementation and
the intended behavior.

## Responsible-Use Conclusion

Explainability and passing tests do not make a recommender automatically fair or
accurate. Responsible use requires clear scope, honest confidence language,
representative data, human review, privacy protections, and continued evaluation
as the catalog and users change. This project provides an auditable foundation,
but it should remain an educational prototype until evaluated with broader data
and diverse real users.
