- Task:
  - Fuzzy Inference System.
  - Context-Aware Song Recommender System.
- Dataset:
  - GitHub: https://github.com/orzanai/Moodify.
  - Kaggle: https://www.kaggle.com/datasets/ianktoo/moodify-data.
  - Methodology of Data Collection:
    - Principle: **Wisdom of Crowds** which encompasses four distinct emotions (happiness, sadness, calmness, and energy).
    - Tool: Spotify API.
    - How: Accessing songs from extensively listened-to playlists and user-curated selections.
- Methodology of Project Development:
  - Overview:
    - Context:
      - type of project: research project.
      - available variables = `['danceability', 'speechiness', 'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo', 'arousal', 'song_uri', 'mood']` with $arousal \approx energy \times loudness^{0.20}$.
      - unique values of `mood` = happy, energetic, sad, and calm.
    - goals: personalized recommender system + fuzzy reasoning + make a contribution (*novelty*).
    - tags: fuzzy mamdani, fuzzy sugeno, context-aware recommender system, data-driven, and russel's circumplex emotion model.
    - outcome:
      - jupyter notebooks of EDA, pre-processing, and backbone development.
      - research paper / medium.
      - application (e.g. Streamlit).
  - Exploratory Data Analysis:
    - univariate analysis.
      - descriptive statistics of numerical features.
      - histograms and boxplots of numerical features.
      - bar plot of mood.
      - check for outliers existence.
    - bivariate and/or multivariate analysis.
      - numerical variables vs mood:
        - histograms.
        - boxplots.
        - heatmap of pearson correlation.
        - heatmap of spearman correlation.
        - looking for the most representative arousal variable based on geometrical-POV of russel's circumplex emotion model.
          - random stratified sampling by `mood`.
          - normalize `loudness` and `tempo` to [0, 1].
          - define promising candidates of numerical variables that can represent `arousal` well:
            - arousal is a measure of how activated, energized, or intense a feeling, emotion, or physiological state is.
            - arousal v0 = energy.
            - arousal v1 = loudness.
            - arousal v2 = tempo.
            - arousal v3 = danceability.
            - based on evaluation of four variables above, determine the strongest between the combination of two strongest single variable using either linear weighted sum or power interaction product. Then make those as new candidates for the need of doing grid-search to find the best hyperparameters.
            - linear weighted sum $\rightarrow$ $\text{arousal} = \alpha \cdot \text{energy} + (1 - \alpha) \cdot \text{loudness}$ ; treat $\alpha$ as a tunable hyperparameter.
            - power interaction product $\rightarrow$ $\text{arousal} = \text{energy}^\alpha \cdot \text{loudness}^\beta$ ; treat $\alpha$ and $\beta$ as tunable hyperparameters.
          - evaluation flow for candidates:
            - initialization:
              ```
              2D cartesius coordinates of Russel's circumplex emotion model:
              - x-axis = valence.
              - y-axis = arousal.
              - two types 2D cartesius coordinates, they are: data-driven 2D coordinates where axis based on median of its corresponding variable and theoretical 2D coordinates where axis for x and y equals to 0,5.
              expected_quadrant = {
                  'happy':     [(True, True)],
                  'energetic': [(True, True), (False, True)],
                  'calm':      [(True, False)],
                  'sad':       [(False, False)]
              }
              theoretical_arousal = {'energetic': 4, 'happy': 3, 'calm': 2, 'sad': 1}
              ideal_angle = {
                  'happy': [45],
                  'energetic': [45, 135],
                  'calm': [-45],
                  'sad': [-135]
              }
              high_arousal_moods = ['happy', 'energetic']
              low_arousal_moods  = ['calm', 'sad']
              two types of centroids per mood:
              - mean
              - median
              ```
            - evaluation metrics:
              - Kruskal-Wallis test for separability of unique classes in `mood`.
              - On expected quadrant performance of observed samples:
                - binary-like evaluation $\rightarrow$ fall on expected quadrant or not? $\rightarrow$ [macro-averaged f1-score for data-driven and theoretical] + [balanced accuracy for data-driven and theoretical].
                - per-mood accuracy for data-driven and theoretical.
              - On expected quadrant performance of centroids:
                - how many centroids fall on expected quadrant?
                - mean centroid and median centroid of data-driven and theoretical.
                - $n/4$.
              - On ideal angle performance:
                - circular angular errors (sample-level and centroid-level for data-driven and theoretical).
                - circular MAE.
              - Spearman correlation.
              - Cohen's d.
              - Silhouette.
            - hyperparameter tuning guide:
              - goal:
                - maximizing the composite score.
                - composite score = 
              - linear weighted sum:
                - $\alpha \in [0.0, 1.0]$ with step $0.05$.
                - after finding the best hyperparameter, do fine-tuning by fine-grid around the best hyperparameter with small step.
              - power interaction product:
                - $\alpha \in [0.0, 3.0]$ with step $0.5$.
                - $\beta \in [0.0, 3.0]$ with step $0.5$.
                - after finding the best hyperparameters, do fine-tuning by fine-grid around the best hyperparameters with small step.
    - determine which features should be used and which feature should be excluded for system.
  - Pre-processing:
    - handle outliers:
      - exclude tempo with values equal to zero.
      - winsorization on tempo by lower-capping its actual value to its 1st percentile value.
    - feature scaling:
      - MinMax scaling on `tempo` and  `loudness`.
    - feature creation:
      - based on EDA, $arousal \approx energy \times loudness^{0.20}$ is the most representative value for arousal.
    - feature selection:
      - exclude unused columns in system.
  - Backbone Development:
    - Fuzzy Inference System Development:
      - Fuzzy Engine for Mood Profiling:
        - input design:
          - variables = [valence, arousal, acousticness, danceability].
          - rationale = in term of separability, these features are good enough to separate moods.
          - linguistic variable design for each input variables:
            - valence = <fulfill>.
            - arousal = <fulfill>.
            - acousticness = <fulfill>.
            - danceability = <fulfill>.
          - membership functions design:
            - <fulfill>
        - rules definition:
          - <fulfill>.
        - defuzzification method:
          - mamdani.
          - sugeno.
        - output design:
          - variable = 4D-vector of mood membership degree.
          - rationale = 
          - linguistic variable design for output variable = 
        - output quality evaluation:
          - <fulfill>.
      - Fuzzy Engine for Texture Music Index:
        - input design:
          - variables = <fulfill>.
          - rationale = <fulfill>.
          - linguistic variable design for each input variables:
            - var 1 = <fulfill>.
            - var 2 = <fulfill>.
            - var n = ... <fulfill>.
        - rules definition:
          - <fulfill>.
        - rules justification:
          - <fulfill>
        - output design:
          - variable = a continue value in [0, 1] interval.
          - output → 1 = more synthetic ; output → 0 = more organic.
          - rationale = <fulfill>.
          - linguistic variable design for output variable = <fulfill>.
        - defuzzification method:
          - mamdani.
          - sugeno.
        - output quality evaluation:
          - <fulfill>.
    - Recommender System Flow:
      - user input:
        - current moods = sliders per four moods [0, 1].
        - target moods (optional for mood transition feature ; Iso-Principle) = sliders per four moods [0, 1].
        - texture music index (optional for additional preference)= sliders of texture index preference [0, 1].
      - recommendation mode:
        - static mode:
          - definition: target of evaluation emotion is current moods.
          - without texture music index:
            - $\text{Score} = \text{CosineSimilarity}\!\left(\text{moods}_{\text{user}}, \mathbf{v}_{\text{mood}}\right) = \cos \left( \mathbf{m}_{\text{user}}, \begin{bmatrix} \mu_1 \\ \mu_2 \\ \mu_3 \\ \mu_4 \end{bmatrix} \right) = \cos \left( \mathbf{m}_{\text{user}}, \mathbf{v}_{\text{mood}} \right)$
          - with texture music index:
            - $\text{Score} = \gamma \cdot \cos \left( \mathbf{m}_{\text{user}}, \mathbf{v}_{\text{mood}} \right) + (1 - \gamma) \cdot \left( 1 - |Texture_{\text{pref}} - Texture_{\text{track}}| \right)$
            - treat gamma as tunable parameter.
        - mood transition mode:
          - definition: system creates N stepwise linear interpolation points from current moods to target moods in order to create mood-transition playlist.
          - without texture music index:
            - 
          - with texture music index:
            - 

- Novelty and/or Contribution:
  - s
- Ablation on evaluation, methodology used, computational cost, etc:
  - s
- Note:
  - Project background could be inspired from https://informatika.stei.itb.ac.id/~rinaldi.munir/Matdis/2024-2025/Makalah/Makalah-IF1220-Matdis-2024%20(87).pdf by filling its gaps from our project.