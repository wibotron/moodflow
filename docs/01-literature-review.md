#### Paper 1
- Title: Modeling Music Preferences with Fuzzy Logic for Personalized Recommendation Systems
- Author & Year: Qodri Azkarayan (IF1220 Matdis ITB, 2024)
- Original Source: https://informatika.stei.itb.ac.id/~rinaldi.munir/Matdis/2024-2025/Makalah/Makalah-IF1220-Matdis-2024%20(87).pdf
- Local Path: [Makalah Matdis](<../references/Makalah-IF1220-Matdis-2024 (87) (1).pdf>)
- Pillar: primary inspiration & direct baseline
- Objective: build a fuzzy logic-based music recommender system that models subjective and dynamic user preferences (age, mood, listening time, and preferred tempo) to recommend music genres and song titles.
- Methodology:
  - implements a Mamdani-style fuzzy control system using `scikit-fuzzy` (`trimf` and `trapmf` membership functions).
  - maps 4 heuristic user inputs (age, 0–10 sad-to-happy mood scale, listening hour, and BPM tempo) into a single crisp recommendation score (0–100) mapped to 5 genres (Classical, Ballad, Hip-hop, EDM, Pop).
  - randomly selects 3 songs from a small hardcoded genre-to-song dictionary.
- Key Findings:
  - demonstrates qualitatively through 2 user test cases (young/happy/afternoon/fast -> Pop; adult/sad/evening/slow -> Ballad) that fuzzy membership functions and IF-THEN rules handle imprecise user preferences flexibly and transparently.
- Limitations / Gaps:
  - heuristic membership function boundaries with no data-driven calibration.
  - oversimplified 1D mood representation (sad-to-happy only), omitting the orthogonal arousal dimension.
  - genre-level mapping backed by a tiny static dictionary and random track sampling, rather than continuous audio-feature profiling across large-scale song catalogs.
  - single Mamdani architecture with no Mamdani vs Sugeno trade-off analysis or scalability benchmark.
  - no quantitative evaluation metrics, no acoustic-texture preference modeling, and no mood-transition (Iso-Principle) mechanism.
- Relevance to Project: serves as the primary problem inspiration; our project directly addresses all of its structural gaps via data-driven Russell circumplex arousal engineering, decoupled dual FIS (4D mood profiling + organic-to-synthetic texture index), Mamdani vs Sugeno ablation over ~278k Spotify tracks, and Iso-Principle playlist generation.

#### Paper 2
- Title: A Circumplex Model of Affect
- Author & Year: James A. Russell (Journal of Personality and Social Psychology, Vol. 39, No. 6, pp. 1161–1178, 1980)
- Original Source: https://doi.org/10.1037/h0077714
- Pillar: foundational affective psychology
- Objective: establish a unified spatial model explaining how human affective states are systematically interrelated rather than existing as independent discrete categories.
- Methodology:
  - applies multidimensional scaling, factor analysis, and circular ordering analyses to self-reported and judged emotion terms.
  - organizes affective states along a 2D circular geometry spanned by two orthogonal bipolar dimensions: pleasure–displeasure (`valence`, horizontal axis) and arousal–sleepiness (`arousal`, vertical axis).
- Key Findings:
  - affective terms form a continuous circular structure (circumplex) in which semantically similar moods lie adjacent on the perimeter and opposite moods lie across the origin (e.g., happy/excited vs sad/depressed, tense/energetic vs calm/relaxed).
- Limitations / Gaps:
  - psychological model based on verbal affect descriptors rather than raw acoustic signals; operationalizing continuous valence and arousal from computational audio descriptors requires empirical domain validation.
- Relevance to Project: forms the theoretical geometric backbone for validating candidate `arousal` formulations (quadrant structure, angular poles, high-vs-low arousal polarity) and designing the core `valence`–`arousal` rules in the Mood Profiling FIS.

#### Paper 3
- Title: An Experiment in Linguistic Synthesis with a Fuzzy Logic Controller
- Author & Year: E. H. Mamdani and S. Assilian (International Journal of Man-Machine Studies, Vol. 7, Issue 1, pp. 1–13, 1975)
- Original Source: https://doi.org/10.1016/S0020-7373(75)80002-2
- Pillar: foundational fuzzy inference system (Mamdani)
- Objective: demonstrate that human heuristic control rules expressed in natural linguistic terms can be formalized into an automated fuzzy inference controller.
- Methodology:
  - introduces the classic Mamdani FIS pipeline: fuzzification of crisp inputs, compositional rule evaluation using `min`/`max` operators over linguistic IF-THEN rules, fuzzy output aggregation, and defuzzification (e.g., center of gravity / centroid) to recover a crisp control action.
- Key Findings:
  - linguistic fuzzy rule bases produce smooth, interpretable control surfaces robust to noise and imprecision without requiring exact analytical equations.
- Limitations / Gaps:
  - centroid defuzzification requires numerical integration over discretized output universes, making Mamdani inference computationally expensive when applied repeatedly across large-scale datasets (hundreds of thousands of items).
- Relevance to Project: provides the high-interpretability FIS architecture evaluated in our Mood Profiling and Texture Music Index engines, and serves as the interpretability benchmark in our Mamdani vs Sugeno ablation.

#### Paper 4
- Title: Fuzzy Identification of Systems and Its Applications to Modeling and Control
- Author & Year: Tomohiro Takagi and Michio Sugeno (IEEE Transactions on Systems, Man, and Cybernetics, Vol. SMC-15, Issue 1, pp. 116–132, 1985)
- Original Source: https://doi.org/10.1109/TSMC.1985.6313399
- Pillar: foundational fuzzy inference system (Takagi-Sugeno)
- Objective: formulate a mathematically tractable fuzzy modeling framework whose rule consequents are crisp constants (zero-order) or linear functions (first-order) of input variables.
- Methodology:
  - retains fuzzy linguistic antecedents while replacing fuzzy output sets with deterministic consequent functions, computing final crisp outputs via a closed-form weighted average of rule firing strengths.
- Key Findings:
  - achieves smooth interpolation across local input regions with significantly lower computational overhead than Mamdani centroid integration and straightforward compatibility with data-driven optimization.
- Limitations / Gaps:
  - consequent functions are less intuitively linguistic than Mamdani output membership shapes, creating a well-known trade-off between semantic transparency and computational efficiency.
- Relevance to Project: serves as the scalable FIS counterpart in our comparative ablation against Mamdani across ~278k tracks, allowing us to quantify fidelity vs inference-time trade-offs for both Mood Profiling and Texture Music Index engines.

#### Paper 5
- Title: Audio Features for Music Emotion Recognition: A Survey
- Author & Year: Renato Panda, Ricardo Malheiro, and Rui Pedro Paiva (IEEE Transactions on Affective Computing, Vol. 14, No. 1, pp. 68–88, 2023)
- Original Source: https://doi.org/10.1109/TAFFC.2020.3032373
- Pillar: music emotion recognition & audio feature taxonomy
- Objective: systematically survey acoustic and musical audio features used in Music Emotion Recognition (MER) and map their empirical relationships with emotional dimensions such as valence and arousal.
- Methodology:
  - synthesizes MER studies across musical dimensions (dynamics, rhythm, timbre, harmony, melody, expressivity) mapped onto dimensional models (Russell/Thayer valence–arousal) and discrete mood taxonomies.
- Key Findings:
  - arousal is consistently and strongly predictable from dynamics-related and rhythmic audio features (such as energy, loudness, and tempo).
  - valence is inherently more ambiguous acoustically and harder to predict from low-level audio descriptors alone, often exhibiting lower separability and class overlap.
  - timbral and production-oriented acoustic features (e.g., acousticness, spectral/instrumental texture) provide complementary information orthogonal to core valence–arousal axes.
- Limitations / Gaps:
  - most surveyed MER pipelines treat mood classification via black-box machine learning classifiers rather than interpretable fuzzy reasoning or end-to-end context-aware playlist recommendation.
- Relevance to Project: justifies our candidate pool for engineering `arousal` (`energy`, `loudness`, `tempo`, `danceability`), explains why `valence` exhibits weaker separability in Moodify EDA, and supports introducing a dedicated Texture Music Index engine orthogonal to mood.

#### Paper 6
- Title: Validating Spotify's "Valence," "Energy," and "Danceability" Audio Features for Music Psychology Research
- Author & Year: Dianna Vidas, Lewis Nitschinsk, Margaret S. Osborne, and Nikki S. Rickard (Music Perception: An Interdisciplinary Journal, Vol. 44, Issue 1, pp. 40–53, 2026)
- Original Source: https://doi.org/10.1525/mp.2026.2463161
- Pillar: empirical validity of Spotify audio features
- Objective: empirically test whether Spotify's proprietary, computationally derived audio features (`valence`, `energy`, `danceability`) accurately correspond to subjective human emotional perception.
- Methodology:
  - recruited 244 listeners who rated 40 song excerpts (20–30 seconds each) on perceived mood/valence, energy/arousal, danceability, familiarity, and enjoyment, and compared human judgments against Spotify API feature values.
- Key Findings:
  - Spotify's `energy` exhibits a strong positive association with human subjective ratings of arousal.
  - Spotify's `valence` shows only a moderate positive association with human mood ratings, confirming noticeable divergence between automated positivity estimates and subjective emotional perception.
- Limitations / Gaps:
  - limited to 40 excerpts and does not explore composite arousal engineering or fuzzy multi-feature correction for Spotify's valence bias.
- Relevance to Project: provides peer-reviewed empirical grounding for documenting Spotify API limitations in Moodify (specifically explaining why `calm` instrumental/ambient tracks frequently receive low Spotify `valence < 0.5`), motivating why `acousticness` and `danceability` are needed alongside `valence` and `arousal` inside the Mood Profiling FIS, and why our arousal optimization metric must isolate `valence` confounding.

#### Paper 7
- Title: Context Aware Recommendation Systems: A Review of the State of the Art Techniques
- Author & Year: Saurabh Kulkarni and Sunil F. Rodd (Computer Science Review, Vol. 37, p. 100255, 2020)
- Original Source: https://doi.org/10.1016/j.cosrev.2020.100255
- Pillar: context-aware recommender systems (CARS)
- Objective: review architectures, contextual modeling paradigms, and open challenges in Context-Aware Recommender Systems across domains including multimedia and music.
- Methodology:
  - categorizes CARS into contextual pre-filtering, contextual post-filtering, and contextual modeling, analyzing how dynamic user states (mood, activity, time, environment) interact with item representations.
- Key Findings:
  - traditional CF and static CBF struggle with transient, subjective user contexts and cold-start conditions.
  - identifies fuzzy logic as a particularly promising soft-computing paradigm for modeling ambiguous and real-time user contexts, while warning that scalability and computational overhead remain key practical barriers.
- Limitations / Gaps:
  - survey paper without a concrete dual-FIS music recommendation implementation or empirical Mamdani vs Sugeno scalability benchmark.
- Relevance to Project: positions our system formally within CARS contextual modeling (using real-time user mood vectors and optional texture preferences without requiring historical user-item logs) and motivates our computational cost ablation for real-time deployment.

#### Paper 8
- Title: Harmonizing Emotions and Music with Fuzzy Intelligence for Personalized Recommendations
- Author & Year: Azat Aldeshev, Sanzhar Seitbekov, Amandyk Kartbayev, Parasat Tynysbekov, O. Dairov, and N. Momynkul (2025 IEEE 5th International Conference on Smart Information Systems and Technologies [SIST], pp. 1–5, 2025)
- Original Source: https://doi.org/10.1109/SIST61657.2025.11139164
- Pillar: fuzzy emotion-based music recommender systems (recent IEEE state of the art)
- Objective: design a real-time emotion-aware music recommendation framework that adapts Russell's circumplex model using fuzzy intelligence to handle emotional subjectivity.
- Methodology:
  - combines a Fuzzy Inference System for facial emotion recognition (evaluated on RaFD) with a Fuzzy Nearest-Mean classifier for music emotion categorization mapped onto Russell's circumplex model to generate emotion-matched playlists.
- Key Findings:
  - achieves 91% facial emotion recognition accuracy and 87% music emotion classification accuracy, demonstrating that fuzzy reasoning effectively captures overlapping emotional states and enhances personalized music matching.
- Limitations / Gaps:
  - depends on external camera/facial capture rather than explicit multi-mood user control, limiting user agency when listeners want to regulate rather than mirror their mood.
  - focuses on static mood matching with no Iso-Principle emotional trajectory transition.
  - does not decouple acoustic/synthetic music texture preferences from affective mood profiling, nor benchmark Mamdani vs Sugeno efficiency at large catalog scale.
- Relevance to Project: represents a closely aligned recent IEEE benchmark, sharply highlighting our distinctive contributions: decoupled dual-FIS (4D mood profile + organic/synthetic texture index), objective arousal feature engineering, Mamdani vs Sugeno ablation on 278k tracks, and Iso-Principle mood-transition playlists.

#### Paper 9
- Title: Use of the Iso Principle as a Central Method in Mood Management: A Music Psychotherapy Clinical Case Study
- Author & Year: Annie Heiderscheit and Amy Madson (Music Therapy Perspectives, Vol. 33, Issue 1, pp. 45–52, 2015)
- Original Source: https://doi.org/10.1093/mtp/miu042
- Pillar: music therapy & Iso-Principle theoretical foundation
- Objective: demonstrate the clinical application of the Iso-Principle—matching music to a listener's initial emotional state before gradually shifting musical characteristics toward a desired target mood—for emotion regulation.
- Methodology:
  - clinical case study designing structured, patient-tailored transition playlists that mirror baseline negative affect and progressively shift tempo, energy, and emotional tone toward calmer or more positive states.
- Key Findings:
  - abrupt mood-mismatching music can trigger psychological resistance or alienation, whereas gradual Iso-Principle sequencing facilitates smoother emotional validation and sustained mood regulation.
- Limitations / Gaps:
  - manually curated clinical workflow without automated vector-space interpolation or algorithmic track-retrieval scoring over large digital catalogs.
- Relevance to Project: provides the clinical and psychological rationale for our Mood Transition Mode, motivating stepwise linear (and smooth easing) interpolation between `current moods` and `target moods` rather than jumping directly to target-mood songs.

#### Paper 10
- Title: Music Listening According to the Iso Principle Modulates Affective State
- Author & Year: Katrin Starcke and Richard von Georgi (Musicae Scientiae, Vol. 28, No. 1, pp. 131–142, 2024)
- Original Source: https://doi.org/10.1177/10298649231175029
- Pillar: empirical validation of Iso-Principle playlists
- Objective: empirically test whether structured music listening sequences following the Iso-Principle measurably modulate listeners' affective states (valence and arousal) compared to non-gradual listening conditions.
- Methodology:
  - controlled experimental study evaluating self-reported affective changes across curated song sequences ordered progressively along emotional dimensions.
- Key Findings:
  - confirms experimentally that gradual Iso-Principle playlist progression effectively modulates affective state, supporting its transfer from clinical music therapy into everyday digital listening and automated playlist generation.
- Limitations / Gaps:
  - relies on pre-selected experimental song sets rather than an automated context-aware recommender engine capable of dynamically interpolating arbitrary multi-dimensional mood vectors and timbral texture preferences.
- Relevance to Project: strengthens the empirical justification for operationalizing the Iso-Principle computationally inside our CARS recommender flow and evaluating transition playlists via trajectory adherence and step-to-step smoothness.

#### Paper 11
- Title: Handbook on Constructing Composite Indicators: Methodology and User Guide
- Author & Year: OECD / European Commission Joint Research Centre — Michela Nardo, Michaela Saisana, Andrea Saltelli, Stefano Tarantola, Anders Hoffmann, and Enrico Giovannini (OECD Publishing, 2008)
- Original Source: https://doi.org/10.1787/9789264043466-en
- Pillar: multi-criteria composite score methodology
- Objective: provide formal statistical and methodological best practices for designing, normalizing, weighting, aggregating, and validating multi-dimensional composite indicators.
- Methodology:
  - analyzes mathematical properties of linear (compensatory) vs geometric (partially non-compensatory) aggregation, collinearity/double-counting among sub-indicators, normalization bounds, and robustness/sensitivity testing across weighting schemes.
- Key Findings:
  - additive linear weighted sums permit full compensability (poor performance in one critical criterion can be masked by high scores in others) and distort effective weights when correlated indicators are double-counted.
  - geometric aggregation over orthogonal, consistently scaled sub-indicators—paired with sensitivity analysis across weights—produces more defensible and rank-stable composite rankings.
- Limitations / Gaps:
  - general statistical handbook not tailored specifically to affective geometry or fuzzy feature selection.
- Relevance to Project: directly underpins our upgraded Composite Score V2 design for `arousal` candidate selection (replacing redundant additive scoring with non-compensatory weighted geometric aggregation over orthogonal chance-adjusted pillars, validated via weight sensitivity and Leave-One-Metric-Out ablation).

---

#### Literature Synthesis & Research Gap Matrix

| Study | Affective Model | Arousal Feature Engineering | Fuzzy Architecture | Mamdani vs Sugeno Comparison | Music Texture Preference | Mood Transition (Iso-Principle) | Quantitative Scale / Evaluation |
|---|---|---|---|---|---|---|---|
| Azkarayan (2024) | 1D mood (0–10) | none (uses BPM input only) | single heuristic Mamdani (genre score) | no | no | no | qualitative only (2 test cases, small dict) |
| Panda et al. (2023) | 2D Russell / Thayer survey | discusses energy, loudness, tempo | survey (mostly ML/DL MER) | no | notes timbre as separate cue | no | literature synthesis |
| Vidas et al. (2026) | 2D valence–arousal validation | validates raw Spotify `energy` | none | no | no | no | 244 listeners, 40 excerpts |
| Kulkarni & Rodd (2020) | CARS contextual review | none | recommends fuzzy CARS conceptually | no | no | no | literature synthesis |
| Aldeshev et al. (2025) | 2D Russell circumplex | audio features + FER | FIS (FER) + Fuzzy Nearest-Mean | no | no | no | RaFD + MEC accuracy (static matching) |
| Heiderscheit & Madson (2015); Starcke & von Georgi (2024) | affective mood states | manual musical progression | none | no | no | yes (clinical / experimental) | manual playlists (no CARS engine) |
| Proposed Project (Berfuzziversity) | 2D Russell + 4D continuous mood vector | objective 2-stage Composite Score V2 | decoupled dual data-driven FIS (Mood + Texture) | yes (fidelity, separability, latency) | yes (continuous organic-to-synthetic index) | yes (stepwise 4D interpolation + texture) | ~278k Spotify tracks + multi-metric ablation |

- Synthesis of Identified Gaps:
  - gap 1 (arousal operationalization & evaluation rigor): existing Spotify-based mood recommenders either adopt raw `energy` uncritically or evaluate 2D quadrants without accounting for Spotify's documented `valence` bias (Vidas et al., 2026), chance-level asymmetry, or scale calibration needed by fuzzy membership functions.
  - gap 2 (monolithic & heuristic fuzzy design): prior fuzzy music recommenders (e.g., Azkarayan, 2024) rely on handcrafted rules and coarse 1D mood/genre outputs, lacking data-driven membership calibration, multi-mood 4D membership vectors, and Mamdani vs Sugeno scalability benchmarks at 278k-track scale.
  - gap 3 (coupled mood and production texture): current emotion-aware systems conflate emotional mood with acoustic/electronic sound production, preventing users from expressing orthogonal preferences (e.g., calm synthetic ambient vs calm organic piano).
  - gap 4 (static-only emotion matching): most fuzzy CARS implementations only match current emotion statically (Aldeshev et al., 2025), leaving clinically validated Iso-Principle gradual mood regulation (Heiderscheit & Madson, 2015; Starcke & von Georgi, 2024) unintegrated into interpretable fuzzy vector-space recommendation.
