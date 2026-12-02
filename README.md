# Asthma-clinical-classification

## Classificazione Clinica dell'Asma e Explainable AI

Studio comparativo e riproducibile di algoritmi di Machine Learning e Deep Learning per la classificazione binaria dell'asma su dati clinici fortemente sbilanciati, integrando pipeline anti-data leakage, strategie di bilanciamento (**SMOTENC** e pesatura delle classi) e selezione delle feature guidata da **Explainable AI (SHAP e Feature Importance)**.

---

## Dataset

Il progetto utilizza l'**Asthma Disease Dataset**, composto da **2.392 pazienti** descritti originariamente da **29 variabili** relative a fattori demografici, stile di vita, esposizioni ambientali, storia allergica, parametri spirometrici (`FEV1`, `FVC`) e sintomatologia.

A seguito della pulizia iniziale — rimozione dell'identificativo `PatientID`, della colonna costante `DoctorInCharge` e separazione della variabile target `Diagnosis` — lo spazio predittivo comprende **26 feature eterogenee**:

- **14 variabili binarie** (es. `Gender`, `Smoking`, `PetAllergy`, `FamilyHistoryAsthma`, sintomi clinici);
- **2 variabili categoriche nominali** (`Ethnicity`, `EducationLevel`);
- **10 variabili continue** (antropometriche, ambientali e di funzionalità polmonare).

Il dataset presenta un **forte sbilanciamento di classe**: **2.268 soggetti negativi** (`Diagnosis = 0`, 94,8%) contro **124 pazienti positivi** (`Diagnosis = 1`, 5,2%).

---

## Pipeline e Metodologia

### 1. Analisi Esplorativa (EDA) e Preprocessing anti-data leakage
- Analisi distributiva univariata e stratificata per target (istogrammi, countplot, boxplot) e analisi delle correlazioni lineari, che evidenzia associazioni molto deboli tra singole feature e diagnosi.
- Costruzione di una pipeline modulare tramite `ColumnTransformer` per garantire che tutte le trasformazioni vengano calcolate esclusivamente sui fold di training, prevenendo il *data leakage*:
  - **Variabili nominali:** codifica tramite *One-Hot Encoding*;
  - **Variabili binarie:** mantenute nel formato numerico originario;
  - **Variabili continue:** standardizzazione (*feature scaling*).

### 2. Gestione dello Sbilanciamento
Confronto sistematico tra tre configurazioni sperimentali per ciascun algoritmo:
1. **Sbilanciato (Baseline):** addestramento sulla distribuzione originale.
2. **Bilanciato:** confronto tra over-sampling sintetico per dati misti (**SMOTENC**, interpolazione lineare per le continue e moda sui *k* vicini per categoriche/binarie) e **pesatura nativa delle classi** (`scale_pos_weight` su XGBoost e `class_weight`).
3. **Filtered (XAI-driven):** riaddestramento sul sottoinsieme di feature più informative selezionate tramite interpretabilità.

### 3. Modelli a Confronto e Validazione
Sono stati confrontati **7 modelli** suddivisi in **3 famiglie algoritmiche**:
- **Alberi Decisionali & Ensemble:** Decision Tree (CART), Random Forest, XGBoost.
- **Modelli Lineari e Kernel:** Regressione Logistica Lineare, Regressione Logistica Polinomiale, Support Vector Machine (SVM).
- **Reti Neurali:** Multi-Layer Perceptron (MLP) con ottimizzatore Adam, *Binary Cross-Entropy*, regolarizzazione L2 e Dropout (monitoraggio su Recall e PR-AUC).

L'ottimizzazione degli iperparametri è stata eseguita tramite **Grid Search** e **Randomized Search** all'interno di una **Stratified K-Fold Cross-Validation**, valutando le prestazioni tramite predizioni *out-of-fold* (`cross_val_predict`) su **F1-Score (classe positiva)**, Precision, Recall, ROC-AUC e curve Precision-Recall. Il miglior candidato di ciascuna famiglia è stato infine valutato su un **test set indipendente**.

### 4. Explainable AI (XAI) e Feature Selection
Per verificare la coerenza clinica dei pattern appresi e guidare il filtraggio delle feature sono state combinate due metodologie complementari:
- **Feature Importance:** importanza nativa *Mean Decrease in Impurity* (MDI) per i modelli ad albero, magnitudo e segno dei coefficienti per le regressioni logistiche, **Permutation Importance** per SVM e Rete Neurale.
- **Valori SHAP (SHapley Additive exPlanations):** analisi globale e locale (*beeswarm plot*) tramite explainer dedicati (`TreeExplainer`, `LinearExplainer`, `DeepExplainer` e `KernelExplainer` con campionamento del background tramite **K-Means** per SVM).

---

## Risultati Sperimentali

### Confronto dei modelli in Cross-Validation (migliore configurazione per modello)

| Modello | Configurazione migliore | Accuracy | Precision | Recall | F1-Score (Classe 1) | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | Filtered | 0.845 | 0.116 | 0.299 | **0.167** | 0.548 |
| **SVM** | Filtered | 0.863 | 0.097 | 0.195 | **0.129** | 0.480 |
| **Neural Network (MLP)** | Filtered | 0.743 | 0.077 | 0.356 | **0.126** | 0.540 |
| **Logistic Regression** | Filtered | 0.667 | 0.073 | 0.460 | **0.126** | 0.565 |
| **XGBoost** | Filtered | 0.831 | 0.085 | 0.230 | **0.124** | 0.540 |
| **Decision Tree (CART)** | SMOTENC | 0.777 | 0.074 | 0.287 | **0.118** | 0.538 |
| **Polynomial Logistic Regression** | SMOTENC | 0.844 | 0.082 | 0.195 | **0.115** | 0.496 |

### Validazione finale su Test Set indipendente (miglior candidato per famiglia)

| Modello (Classe 1) | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: |
| **Random Forest (Filtered)** | 0.05 | 0.11 | **0.07** |
| **Neural Network (Filtered)** | 0.04 | 0.16 | **0.07** |
| **SVM (Filtered)** | 0.01 | 0.03 | **0.02** |

### Evidenze principali
- **Accuracy fuorviante su dati sbilanciati:** modelli con elevata accuracy (es. SVM con `0.863`) mostrano una capacità limitata di identificare i pazienti positivi, confermando la necessità di valutare F1-Score, Recall e PR-AUC.
- **Efficacia del filtraggio XAI:** per 5 modelli su 7 la selezione delle feature guidata da XAI migliora l'F1-Score in validazione incrociata rispetto alla baseline sbilanciata (con il guadagno più netto su Random Forest, da `0.062` a `0.167`).
- **Limite strutturale del dataset:** il calo parallelo registrato sul test set indipendente da tre paradigmi profondamente diversi (alberi, kernel e reti neurali) dimostra che il collo di bottiglia non risiede negli algoritmi ma nella forte sovrapposizione distributiva tra classi sane e patologiche presenti nei dati, evidenziando la necessità di riorganizzare i dati in modo equo e con valori descrittivi più informativi.

---

## Tecnologie utilizzate

| Area | Tecnologie |
| :--- | :--- |
| **Linguaggio** | Python |
| **Data Analysis & Preprocessing** | pandas, NumPy, scikit-learn (`ColumnTransformer`, `Pipeline`) |
| **Machine Learning** | scikit-learn, XGBoost |
| **Deep Learning** | TensorFlow / Keras |
| **Explainable AI (XAI)** | SHAP (`TreeExplainer`, `LinearExplainer`, `DeepExplainer`, `KernelExplainer`),
