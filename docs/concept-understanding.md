## Soft Computing
- Computing
  - Computing means mapping the given set of inputs to output using a certain method or an algorithm to solve a problem.
  - Input = Antecedent.
  - Output = Consequent.
  - Hard Computing
    - It provides precise results.
    - Algorithm used to solve a problem is unambiguous.
    - The control action is formally defined using an algorithm or a mathematical model.
    - Problems like finding derivatives, integrals, searching & sorting algorithms, finding the shortest path between two points, and many more for which we can get a precise result by using a mathematical model, comes under hard computing.
  - Soft Computing
    - a collection of methodologies that aim to exploit the tolerance of imprecision and uncertainity to achieve tractability, robustness, and low solution cost.
    - Its principle components are fuzzy logic, neuro-computing and probabilistic reasoning.
    - The role model for soft computing is human mind.
    - The result obtained using soft-computing is not precise.
    - The soft computing algorithm may give different results every time for the same problem.
  - Reference: https://medium.com/@sunil.jangir07/soft-computing-introduction-5080ebc34f63

## AI-Reasoning
- AI-Reasoning refers to how AI systems use available information and logical methods to make decisions, solve problems, and generate conclusions.
- Main Components
  - Knowledge Base: a structured storage that contains all the facts, theories, rules, relationships, or experiences representing expertise in a particular domain.
  - Inference Engine: a processing component which task is leveraging knowledge base to make a decisions or draw a conclusions based on input datas.
- Fuzzy Reasoning is one of a type in AI-Reasoning.
- References
  - https://www.ibm.com/think/topics/ai-reasoning
  - https://www.geeksforgeeks.org/artificial-intelligence/types-of-reasoning-in-artificial-intelligence/

## Fuzzy Logic
- >People do not 
require precise, numerical information input, and yet 
they are capable of highly adaptive control. If 
feedback controllers could be programmed to accept 
noisy, imprecise input, they would be much more 
effective and perhaps easier to implement (Lotfi A. Zadeh)
- >As complexity rises, precise statements lose 
meaningful and meaningful statements lose precision 
(Lotfi A. Zadeh)
- Fuzzy logic bridges the precise language of machines with human language that emphasizes meaning or significance.
- Fuzzy logic is developed based on natural language.
- <img src="../assets/fuzzy_001.png" alt="Precision vs Significance" width="500">
- References
  - https://informatika.stei.itb.ac.id/~rinaldi.munir/MetNum/2011-2012/Pengantar%20Logika%20Fuzzy.pdf
  - `references\CAK2HAB3_Fuzzy-Reasoning.pdf`
  - https://www.geeksforgeeks.org/artificial-intelligence/fuzzy-logic-introduction/
  - https://youtube.com/playlist?list=PL4gu8xQu0_5Ix4FzEQkMzi46sPu-8-7tM&si=Qly79JO923r3FLuh

## Fuzzy Reasoning x AI-Reasoning Components

<img src="../assets/fuzzy_002.jpg" alt="Fuzzy Reasoning Components" width="500">

```
                [Input Riil (Crisp)]
                         │
                         ▼
┌─────────────────────────────────────────────────┐
│     MESIN INFERENSI (Inference Engine)          │
│                                                 │
│  1. Fuzzifikasi                                 │
│     Mengubah input riil menjadi derajat         │
│     keanggotaan berdasarkan Fungsi Keanggotaan. │
│                        │                        │
│                        ▼                        │
│  2. Evaluasi Aturan                             │
│     Mencocokkan hasil fuzzifikasi dengan        │
│     aturan IF-THEN (operasi MIN/MAX, dll).      │
│                        │                        │
│                        ▼                        │
│  3. Defuzzifikasi                               │
│     Menggabungkan hasil aturan menjadi          │
│     satu nilai output riil (misal: Centroid).   │
└───────────────────────┬─▲───────────────────────┘
                        │ │
              Membaca / │ │ Akses Aturan & 
            Konsultasi  │ │ Fungsi Keanggotaan
                        ▼ │
┌─────────────────────────────────────────────────┐
│       BASIS PENGETAHUAN (Knowledge Base)        │
│                                                 │
│  - Definisi Semesta Pembicaraan (Variabel)      │
│  - Rumus Matematis Fungsi Keanggotaan           │
│  - Kumpulan Aturan IF-THEN (Fuzzy Rule Base)    │
└─────────────────────────────────────────────────┘
                        │
                        │ (Alur Eksekusi
                        │  Kembali via Engine)
                        ▼
┌─────────────────────────────────────────────────┐
│              PROSES OUTPUT DEFUZZY              │
└───────────────────────┬─────────────────────────┘
                        │
                        ▼
                  [Output Riil (Crisp)]
```

## Context-Aware Recommender Systems
- Recommender Systems are tools that suggest items to users based on their behaviour, preferences or past interactions.
- They help users find relevant products, movies, songs or content without manually searching for them.
- About Context-Aware Recommender Systems:
  - definition:
  - ...
- Reference: https://www.geeksforgeeks.org/machine-learning/what-are-recommender-systems/