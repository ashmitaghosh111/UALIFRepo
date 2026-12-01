# UALIFRepo
A Python-based learning analytics framework for analysing digital learning performance through unified learner profiles, assessment analytics, engagement metrics, learning progression, explainable insights, and evidence-based advisory recommendations.

## Author  

** Ashmita Ghosh **  

## Overview  

> **Transforming fragmented digital learning evidence into unified, explainable learner intelligence.**

UALIF (Unified Adaptive Learning Intelligence Framework) is a research-oriented learning analytics project developed to analyse learner performance in digital education through multiple dimensions of available learning evidence.

The project brings together assessment performance, learning progression, virtual learning environment (VLE) engagement and performance consistency in a unified analytical workflow. It also explores a Unified Learner Profile (ULP), a Digital Learning Passport (DLP), cross-index analysis, evidence-linked explanations and rule-based advisory recommendations.

The current empirical prototype is implemented in Python using the **Open University Learning Analytics Dataset (OULAD)**. A Streamlit dashboard provides interactive views of learner records and analytical outputs.

> **Implementation scope:** The current empirical implementation is based on OULAD. Connections to external LMS, MOOC, certification or coding platforms are part of the broader conceptual direction and should not be interpreted as implemented live integrations. Explanations and recommendations are rule-based and advisory; this project does not claim that recommendations have been proven to improve learning outcomes.

---

## Table of Contents

- [1. Project Overview](#1-project-overview)
- [2. Research Motivation](#2-research-motivation)
- [3. Project Objectives](#3-project-objectives)
- [4. Framework Components](#4-framework-components)
- [5. Learner Intelligence Indices](#5-learner-intelligence-indices)
- [6. Dataset and Empirical Scope](#6-dataset-and-empirical-scope)
- [7. Processing Workflow](#7-processing-workflow)
- [8. Technology Stack](#8-technology-stack)
- [9. Repository Structure](#9-repository-structure)
- [10. Setup and Installation](#10-setup-and-installation)
- [11. Running the Dashboard](#11-running-the-dashboard)
- [12. Outputs and Analytical Artifacts](#12-outputs-and-analytical-artifacts)
- [13. Interpretation and Limitations](#13-interpretation-and-limitations)
- [14. Reproducibility and Data Handling](#14-reproducibility-and-data-handling)
- [15. Future Enhancements](#15-future-enhancements)
- [16. Dataset Acknowledgement](#16-dataset-acknowledgement)
- [17. Academic Context](#17-academic-context)
- [18. License](#18-license)

---

## 1. Project Overview

Digital education platforms generate different forms of learner-related evidence. These may include assessment results, course information, registration records and interaction logs from virtual learning environments. When such evidence is considered separately, it can be difficult to obtain a broader view of a learner's activity and performance.

UALIF proposes a structured framework for organising and analysing these forms of evidence within a unified learner-context representation. The prototype demonstrates data ingestion, quality checks, harmonisation, feature engineering, learner-profile construction, index calculation, cross-index analysis and dashboard-based exploration.

The framework is designed to support analytical interpretation. It is not intended to replace educator judgement or to treat any single index as a definitive measure of ability, mastery or future achievement.

## 2. Research Motivation

Assessment scores provide important information, but they may not describe every aspect of a learner's activity. Engagement patterns, the breadth of interaction, changes in assessment performance and consistency across observations can provide additional context.

UALIF explores how these dimensions can be organised and examined together while considering:

- the availability and quality of the underlying evidence;
- alignment of records to the relevant learner and course-presentation context;
- the distinction between observed data and derived indicators;
- the interpretability of analytical results; and
- the limitations of cohort-relative and proxy-based measures.

## 3. Project Objectives

The main objectives of the project are to:

1. Develop a structured data-processing workflow for the available digital learning dataset.
2. Harmonise learner records around a consistent learner-course-presentation context.
3. Construct a Unified Learner Profile (ULP).
4. Develop a Digital Learning Passport (DLP) representation for organising course, assessment and engagement history.
5. Derive complementary indicators for learning performance, progression, engagement and consistency.
6. Examine relationships and patterns among the derived indices.
7. Provide evidence-linked explanations and rule-based advisory recommendations.
8. Present analytical outputs through an interactive dashboard.
9. Validate data processing, record reconciliation and generated analytical artifacts within the scope of the available dataset.

## 4. Framework Components

| Component | Description |
|---|---|
| Data processing | Data loading, validation, duplicate checks, missing-value analysis and harmonisation. |
| Feature engineering | Preparation of analytical features from assessment and VLE evidence. |
| Unified Learner Profile (ULP) | Consolidated representation of a learner in a course-presentation context. |
| Digital Learning Passport (DLP) | Structured representation of course, assessment and engagement history. |
| Learner intelligence | Calculation and analysis of LPI, LPrI, LEI and LCI. |
| Cross-index analysis | Examination of pairwise relationships, common-population patterns and combined index profiles. |
| Explainability | Evidence-linked explanations and inspection of the sources used in analytical outputs. |
| Recommendations | Rule-based advisory recommendations based on available learner evidence. |
| Dashboard | Interactive exploration of learners, indices, cross-index intelligence, explanations and recommendation analytics. |

## 5. Learner Intelligence Indices

The framework explores four complementary learner intelligence dimensions.

### 5.1 Learning Performance Index (LPI)

The LPI represents assessment performance using available assessment evidence and relative normalisation. Percentile-based values describe relative standing within a comparison group; they are not absolute measures of mastery.

### 5.2 Learning Progression Index (LPrI)

The LPrI examines assessment evidence over time to describe observed progression patterns. Its availability depends on repeated assessment observations and the temporal coverage of the learner's records.

### 5.3 Learning Engagement Index (LEI)

The LEI summarises observed VLE activity using dimensions such as activity volume, breadth and distribution. Interaction counts are behavioural proxies. They do not directly measure attention, effort, understanding or learning.

### 5.4 Learning Consistency Index (LCI)

The LCI examines variation in assessment performance and temporal evidence to describe observed consistency patterns. It should not be interpreted as a validated measure of learner reliability or capability.

**Interpreting the indices:** Coverage and evidence availability differ across learners and indices. Missing evidence should not automatically be interpreted as zero performance or zero engagement. Comparisons should take account of the evidence available for each learner context and the cohort used for normalisation.

## 6. Dataset and Empirical Scope

The prototype uses the **Open University Learning Analytics Dataset (OULAD)**. The source data includes learner information, course information, assessment definitions, assessment submissions, registration records and VLE interaction records.

The raw-data folder in this repository is organised under `dataset/raw/oulad/` and includes these source files:

| File | General content |
|---|---|
| `studentInfo.csv` | Learner demographic and course-outcome information. |
| `studentAssessment.csv` | Learner assessment submission and score records. |
| `assessments.csv` | Assessment definitions and metadata. |
| `vle.csv` | Virtual learning environment resource metadata. |
| `studentRegistration.csv` | Learner registration information. |
| `courses.csv` | Course and presentation information. |
| `studentVle.csv` | Learner interactions with VLE resources. |

The large `studentVle.csv` file may require chunk-based processing depending on available memory.

The repository also contains a `dataset/zip/` directory with archived or separately copied source data. The `dataset/processed/` directory contains derived tables and analytical artifacts generated during the project.

The dataset was accessed through a Kaggle-hosted copy. Kaggle is the access/distribution location used for the copy; it is not the original creator of OULAD.

Stakeholder survey responses, where discussed in the dissertation, are separate requirements and perceived-usefulness evidence. They are not the source records used to calculate the OULAD learner indices.

## 7. Processing Workflow

The implemented OULAD-based workflow can be summarised as follows:

1. Load the required OULAD source tables.
2. Inspect source schemas, missing values, duplicate records and relationships.
3. Validate learner, course and presentation references.
4. Process large VLE interaction data, using chunking where appropriate.
5. Harmonise assessment and engagement evidence to a common learner-course-presentation context.
6. Engineer features from the available assessment and VLE records.
7. Build Unified Learner Profile and Digital Learning Passport outputs.
8. Calculate the learner intelligence indices where sufficient evidence is available.
9. Integrate the available index outputs for cross-index analysis.
10. Generate evidence-linked explanations and rule-based advisory recommendations.
11. Explore the results through the Streamlit dashboard.
12. Review validation, coverage and reconciliation outputs.

This describes the empirical workflow represented by the current project. It does not imply that external learning platforms are connected to the implementation.

## 8. Technology Stack

The project uses the following technologies and libraries:

| Technology | Purpose |
|---|---|
| Python | Main programming language. |
| Pandas | Tabular data processing and transformation. |
| NumPy | Numerical operations. |
| scikit-learn | Supporting analytical and data-science utilities. |
| Streamlit | Interactive dashboard application. |
| Plotly | Interactive data visualisation. |
| Pytest | Test execution, where project tests are available. |

The exact installed versions depend on the Python environment used for a particular run. Refer to the active environment or a verified dependency file when reproducing the setup.

## 9. Repository Structure

The following tree reflects the uploaded project folder listing. Some top-level directories appear as empty or reserved directories in that listing. The `ualif_env/` directory is the local Python virtual environment and is not part of the application source code.

```text
Folder PATH listing
Volume serial number is 4474-CEB5
C:.
|   current_structure.txt
|   
+---analytics
|       feature_engineering.py
|       
+---dashboard
|   |   Ualif_Dashboard.py
|   |   
|   \---pages
|           1_Learner_Explorer.py
|           1_Learner_Explorer.py.bak
|           2_Index_Analysis.py
|           3_Cross_Index_Intelligence.py
|           4_Advanced_XAI.py
|           5_Recommendation_Analytics.py
|           
+---dataset
|   +---processed
|   |   |   assessments.csv
|   |   |   assessment_presentation_comparison.csv
|   |   |   assessment_weight_comparison.csv
|   |   |   business_key_duplicate_report.csv
|   |   |   cohort_correlation_summary.csv
|   |   |   cohort_level_cross_index_correlations.csv
|   |   |   common_population_correlation_details.csv
|   |   |   common_population_correlation_heatmap.png
|   |   |   common_population_pearson_matrix.csv
|   |   |   common_population_spearman_matrix.csv
|   |   |   common_population_validation_summary.csv
|   |   |   courses.csv
|   |   |   cross_index_combination_summary.csv
|   |   |   cross_index_correlations.csv
|   |   |   cross_index_descriptive_summary.csv
|   |   |   cross_index_learner_patterns.csv
|   |   |   cross_index_pairwise_coverage.csv
|   |   |   cross_index_pattern_summary.csv
|   |   |   digital_learning_passport.csv
|   |   |   dlp_assessment_history.csv
|   |   |   dlp_course_learning_history.csv
|   |   |   dlp_engagement_history.csv
|   |   |   exact_duplicate_report.csv
|   |   |   harmonized_assessment_performance.csv
|   |   |   harmonized_vle_engagement.csv
|   |   |   identifier_validation.csv
|   |   |   invalid_assessment_context.csv
|   |   |   invalid_assessment_dates.csv
|   |   |   invalid_assessment_references.csv
|   |   |   invalid_assessment_scores.csv
|   |   |   invalid_final_results.csv
|   |   |   invalid_gender_values.csv
|   |   |   invalid_learner_course_relationships.csv
|   |   |   invalid_registration_dates.csv
|   |   |   invalid_student_references.csv
|   |   |   lci_builder_summary.csv
|   |   |   lci_combined_features.csv
|   |   |   lci_corrected_cohort_summary.csv
|   |   |   lci_corrected_correlation_matrix.csv
|   |   |   lci_corrected_feature_availability.csv
|   |   |   lci_corrected_feature_relationships.csv
|   |   |   lci_corrected_normalization_summary.csv
|   |   |   lci_corrected_normalized_features.csv
|   |   |   lci_corrected_pairwise_sample_sizes.csv
|   |   |   lci_date_level_directional.csv
|   |   |   lci_date_level_directional_summary.csv
|   |   |   lci_date_level_volatility.csv
|   |   |   lci_date_level_volatility_summary.csv
|   |   |   lci_directional_consistency.csv
|   |   |   lci_directional_summary.csv
|   |   |   lci_evidence_summary.csv
|   |   |   lci_feature_analysis.csv
|   |   |   lci_feature_pair_relationships.csv
|   |   |   lci_feature_relationships.csv
|   |   |   lci_feature_relationship_summary.csv
|   |   |   lci_interpretation_summary.csv
|   |   |   lci_interpreted_profiles.csv
|   |   |   lci_learner_scores.csv
|   |   |   lci_normalization_comparison.csv
|   |   |   lci_normalized_features.csv
|   |   |   lci_pairwise_sample_sizes.csv
|   |   |   lci_relative_consistency.csv
|   |   |   lci_volatility_analysis.csv
|   |   |   lci_volatility_summary.csv
|   |   |   lci_weight_sensitivity_overlap.csv
|   |   |   lci_weight_sensitivity_rankings.csv
|   |   |   lci_weight_sensitivity_scores.csv
|   |   |   lci_weight_sensitivity_summary.csv
|   |   |   learner_performance_summary.csv
|   |   |   learner_profile_base.csv
|   |   |   lei_activity_diversity_features.csv
|   |   |   lei_activity_volume_groups.csv
|   |   |   lei_breadth_cohort_summary.csv
|   |   |   lei_breadth_normalization_results.csv
|   |   |   lei_component_correlations.csv
|   |   |   lei_component_correlation_matrix.csv
|   |   |   lei_component_evidence_summary.csv
|   |   |   lei_diversity_robustness_results.csv
|   |   |   lei_feature_correlations.csv
|   |   |   lei_interpretation_summary.csv
|   |   |   lei_interpreted_profiles.csv
|   |   |   lei_reliability_classification_stability.csv
|   |   |   lei_reliability_component_summary.csv
|   |   |   lei_reliability_evidence_summary.csv
|   |   |   lei_reliability_threshold_analysis.csv
|   |   |   lei_volume_normalization_comparison.csv
|   |   |   lei_weight_sensitivity_contributions.csv
|   |   |   lei_weight_sensitivity_distribution.csv
|   |   |   lei_weight_sensitivity_overlap.csv
|   |   |   lei_weight_sensitivity_rankings.csv
|   |   |   lei_weight_sensitivity_scores.csv
|   |   |   lpi_assessment_group_analysis.csv
|   |   |   lpi_assessment_level_summary.csv
|   |   |   lpi_assessment_normalization_comparison.csv
|   |   |   lpi_assessment_normalized_scores.csv
|   |   |   lpi_assessment_weight_analysis.csv
|   |   |   lpi_feature_analysis.csv
|   |   |   lpi_group_normalization_summary.csv
|   |   |   lpi_method_comparison.csv
|   |   |   lpi_normalization_analysis.csv
|   |   |   lpi_performance_classification.csv
|   |   |   lpri_assessment_composition_bias.csv
|   |   |   lpri_assessment_composition_comparison.csv
|   |   |   lpri_assessment_composition_tests.csv
|   |   |   lpri_assessment_progression.csv
|   |   |   lpri_assessment_type_coverage.csv
|   |   |   lpri_bootstrap_confidence_interval.csv
|   |   |   lpri_candidate_model_correlations.csv
|   |   |   lpri_candidate_model_scores.csv
|   |   |   lpri_candidate_model_summary.csv
|   |   |   lpri_comparative_analysis.csv
|   |   |   lpri_composition_robustness_correlations.csv
|   |   |   lpri_composition_robustness_summary.csv
|   |   |   lpri_core_distribution_summary.csv
|   |   |   lpri_core_feature_analysis.csv
|   |   |   lpri_course_kruskal_results.csv
|   |   |   lpri_course_outcome_counts.csv
|   |   |   lpri_course_outcome_means.csv
|   |   |   lpri_course_outcome_medians.csv
|   |   |   lpri_course_outcome_percentages.csv
|   |   |   lpri_course_spearman_results.csv
|   |   |   lpri_date_dimension_correlations.csv
|   |   |   lpri_date_level_features.csv
|   |   |   lpri_date_level_summary.csv
|   |   |   lpri_date_trend_analysis.csv
|   |   |   lpri_date_volatility_analysis.csv
|   |   |   lpri_dimension_validation.csv
|   |   |   lpri_evidence_analysis.csv
|   |   |   lpri_evidence_eligibility.csv
|   |   |   lpri_evidence_group_analysis.csv
|   |   |   lpri_evidence_reliability_analysis.csv
|   |   |   lpri_evidence_threshold_sensitivity.csv
|   |   |   lpri_multiple_testing_correction.csv
|   |   |   lpri_normalization_comparison.csv
|   |   |   lpri_normalization_correlations.csv
|   |   |   lpri_normalization_group_sizes.csv
|   |   |   lpri_normalization_summary.csv
|   |   |   lpri_normalization_validation.csv
|   |   |   lpri_outcome_by_module.csv
|   |   |   lpri_outcome_distribution.csv
|   |   |   lpri_outcome_summary.csv
|   |   |   lpri_outcome_validation_data.csv
|   |   |   lpri_progression_analysis.csv
|   |   |   lpri_progression_disagreement.csv
|   |   |   lpri_progression_stability.csv
|   |   |   lpri_robustness_weight_comparison.csv
|   |   |   lpri_temporal_coverage_analysis.csv
|   |   |   lpri_temporal_evidence_analysis.csv
|   |   |   lpri_temporal_progression_relationship.csv
|   |   |   lpri_trend_analysis.csv
|   |   |   lpri_weight_sensitivity_correlations.csv
|   |   |   lpri_weight_sensitivity_distribution.csv
|   |   |   lpri_weight_sensitivity_rank_changes.csv
|   |   |   lpri_weight_sensitivity_scores.csv
|   |   |   missing_assessment_records.csv
|   |   |   resource_engagement_analysis.csv
|   |   |   student_assessment.csv
|   |   |   student_info.csv
|   |   |   student_registration.csv
|   |   |   ualif_learner_recommendations.csv
|   |   |   ualif_recommendation_details.csv
|   |   |   ualif_recommendation_summary.csv
|   |   |   ualif_xai_component_validation.csv
|   |   |   ualif_xai_explanations.csv
|   |   |   ualif_xai_summary.csv
|   |   |   ulp_quality_report.csv
|   |   |   unified_learner_identity.csv
|   |   |   unified_learner_index_availability.csv
|   |   |   unified_learner_intelligence.csv
|   |   |   unified_learner_intelligence_summary.csv
|   |   |   unified_learner_profile.csv
|   |   |   vle.csv
|   |   |   vle_activity_type_summary.csv
|   |   |   
|   |   \---src
|   |           inspect_dataset.py
|   |           
|   +---raw
|   |   \---oulad
|   |           assessments.csv
|   |           courses.csv
|   |           studentAssessment.csv
|   |           studentInfo.csv
|   |           studentRegistration.csv
|   |           studentVle.csv
|   |           vle.csv
|   |           
|   \---zip
|       |   archive.zip
|       |   assessments.csv
|       |   courses.csv
|       |   studentAssessment.csv
|       |   studentInfo.csv
|       |   studentRegistration.csv
|       |   studentVle.csv
|       |   vle.csv
|       |   
|       \---anonymiseddata
|               assessments.csv
|               courses.csv
|               studentAssessment.csv
|               studentInfo.csv
|               studentRegistration.csv
|               studentVle.csv
|               vle.csv
|               
+---data_processing
|   |   assessment_comparability.py
|   |   assessment_missing_analysis.py
|   |   common_population_validation.py
|   |   context_validator.py
|   |   dataset_relationships.py
|   |   dataset_statistics.py
|   |   data_harmonizer.py
|   |   data_loader.py
|   |   data_validator.py
|   |   duplicate_handler.py
|   |   inspect_final_index_candidates.py
|   |   inspect_index_outputs.py
|   |   inspect_integration_sources.py
|   |   missing_value_analysis.py
|   |   missing_value_handler.py
|   |   semantic_missing_analysis.py
|   |   ualif_final_validation.py
|   |   vle_engagement_processor.py
|   |   
|   \---__pycache__
|           data_loader.cpython-310.pyc
|           
+---documentation
+---explainability
|       ualif_xai_engine.py
|       xai_source_inspection.py
|       
+---intelligence
|   +---cross index
|   |       cross_index_common_population_validation.py
|   |       cross_index_relationship_analysis.py
|   |       
|   +---lci
|   |       lci_builder.py
|   |       lci_corrected_feature_relationship_analysis.py
|   |       lci_corrected_normalization.py
|   |       lci_date_level_directional_consistency.py
|   |       lci_date_level_volatility.py
|   |       lci_directional_consistency.py
|   |       lci_feature_analysis.py
|   |       lci_feature_relationship_analysis.py
|   |       lci_interpretation_layer.py
|   |       lci_normalization_analysis.py
|   |       lci_relative_consistency.py
|   |       lci_volatility_analysis.py
|   |       lci_weight_sensitivity.py
|   |       
|   +---lei
|   |       lei_activity_diversity.py
|   |       lei_breadth_normalization.py
|   |       lei_component_relationship_analysis.py
|   |       lei_data_readiness.py
|   |       lei_diversity_robustness.py
|   |       lei_feature_relationship_analysis.py
|   |       lei_interpretation_layer.py
|   |       lei_reliability_validation.py
|   |       lei_volume_normalization.py
|   |       lei_weight_sensitivity.py
|   |       
|   +---lpi
|   |       lpi_assessment_level_analysis.py
|   |       lpi_assessment_normalization.py
|   |       lpi_feature_analysis.py
|   |       lpi_method_comparison.py
|   |       lpi_normalization_analysis.py
|   |       lpi_performance_classification.py
|   |       lpi_weight_analysis.py
|   |       
|   \---lpri
|           lpri_assessment_composition_analysis.py
|           lpri_assessment_composition_bias.py
|           lpri_candidate_model_comparison.py
|           lpri_candidate_model_scores.py
|           lpri_comparative_analysis.py
|           lpri_composition_robustness.py
|           lpri_core_distribution_analysis.py
|           lpri_core_feature_analysis.py
|           lpri_course_adjusted_validation.py
|           lpri_date_dimension_validation.py
|           lpri_date_level_features.py
|           lpri_date_trend_analysis.py
|           lpri_date_volatility_analysis.py
|           lpri_dimension_validation.py
|           lpri_evidence_analysis.py
|           lpri_evidence_eligibility.py
|           lpri_evidence_group_analysis.py
|           lpri_evidence_reliability_analysis.py
|           lpri_evidence_threshold_sensitivity.py
|           lpri_normalization_comparison.py
|           lpri_normalization_validation.py
|           lpri_outcome_validation.py
|           lpri_progression_analysis.py
|           lpri_progression_disagreement_analysis.py
|           lpri_progression_stability.py
|           lpri_robustness_validation.py
|           lpri_temporal_coverage_analysis.py
|           lpri_temporal_evidence_analysis.py
|           lpri_temporal_progression_relationship.py
|           lpri_trend_analysis.py
|           lpri_weight_sensitivity.py
|           
+---learner_profile
|       dlp_builder.py
|       ulp_builder.py
|       unified_learner_intelligence_builder.py
|       
+---recommendation
|       ualif_recommendation_engine.py
|       
\---ualif_env      # Local virtual environment; exclude from Git
```


## 10. Setup and Installation

### 10.1 Prerequisites

- Python 3.10 or a compatible version.
- pip.
- Git, if cloning the repository.
- Adequate disk space for the dataset and processed outputs.
- Sufficient memory for processing the large VLE interaction file.

### 10.2 Clone the repository

After creating or publishing the Git repository, clone it using:

```bash
git clone <YOUR_REPOSITORY_URL>
cd <YOUR_REPOSITORY_FOLDER>
```

Replace the placeholders with the actual repository URL and folder name.

### 10.3 Create a virtual environment

**Windows PowerShell:**

```powershell
py -3.10 -m venv ualif_env
.\ualif_env\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv ualif_env
source ualif_env/bin/activate
```

If PowerShell prevents script activation due to the local execution policy, use the activation method permitted by your machine's configuration, or invoke the environment's Python executable directly.

### 10.4 Install dependencies

If a complete and verified `requirements.txt` is available in the repository, install dependencies with:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The supplied folder listing does not show a `requirements.txt` file. Create and verify one from the working environment before relying on this command for a fresh installation. Do not assume that a dependency list is complete until the dashboard and processing scripts have been tested with it.

## 11. Running the Dashboard


From the project root, the corresponding Streamlit command is:

```bash
streamlit run ualif_dashboard.py
```

Run this command after activating the Python environment and installing the required packages.

The dashboard may rely on relative paths to processed data and page files. If the project is copied, renamed or reorganised, verify those paths and imports before running it. The command above reflects the file location in the supplied folder listing; successful execution depends on the script's current configuration and dependencies.

## 12. Outputs and Analytical Artifacts

The `dataset/processed/` directory contains generated data and analysis artifacts. The supplied listing includes examples such as:

- harmonised assessment and VLE engagement tables;
- learner profile and Digital Learning Passport outputs;
- LPI assessment-level and normalisation analyses;
- LPrI progression, temporal, evidence and sensitivity analyses;
- LEI activity, breadth, diversity and sensitivity analyses;
- LCI consistency, volatility, normalisation and sensitivity analyses;
- cross-index correlations, learner patterns and common-population summaries;
- XAI explanations and validation outputs;
- recommendation details and summary outputs; and
- data-quality, duplicate, identifier and validation reports.

These are derived artifacts. Their interpretation depends on the input dataset, processing code, parameters, cohort context and evidence coverage.

## 13. Interpretation and Limitations

The results should be interpreted within the following boundaries:

1. **Dataset scope:** The empirical prototype uses OULAD. It does not demonstrate deployed live integrations with other learning platforms.
2. **Cohort dependence:** Relative and percentile-based indicators depend on the comparison population and normalisation approach.
3. **Evidence coverage:** Not every learner context contains all forms of evidence. Index coverage can therefore differ.
4. **Proxy measures:** VLE clicks and activity breadth are indicators of recorded interaction, not direct measures of attention, effort or learning.
5. **Progression evidence:** Progression analysis requires repeated observations and may have lower coverage where temporal evidence is limited.
6. **Explainability scope:** The implemented explanations are evidence-linked and rule-based. They should not be described as SHAP/LIME explanations of a trained predictive model.
7. **Recommendation scope:** Recommendations are advisory and rule-based. Their effectiveness has not been established through an intervention study.
8. **Validation scope:** Data-quality checks, reconciliation and robustness analyses do not by themselves establish psychometric validity, causality or educational effectiveness.
9. **Survey scope:** Stakeholder survey findings are descriptive requirements/perceived-usefulness evidence. They are separate from the OULAD records used to calculate learner indices.

## 14. Reproducibility and Data Handling

For more reliable and reproducible analysis:

- Preserve the original OULAD source files.
- Record the dataset source and version used.
- Record the Python and package versions used for each validated run.
- Keep processing scripts and configuration values under version control.
- Retain validation summaries and processing logs.
- Document manual changes to source files or derived outputs.
- Re-run data-quality and reconciliation checks after changing code or input data.
- Avoid publishing personal, confidential or restricted information.
- Exclude virtual environments, caches and unnecessary generated files from version control.
- Check data redistribution conditions before committing dataset files to a public repository.

## 15. Future Enhancements

Potential future work may include:

- developing and validating data adapters for additional LMS and MOOC sources;
- improving configuration-driven data ingestion and schema mapping;
- strengthening automated tests for data processing and dashboard functionality;
- further evaluating index sensitivity and construct validity;
- evaluating dashboard usability and the clarity of explanations;
- assessing recommendation usefulness through an appropriate study design; and
- improving deployment, documentation and reproducibility.

These items are proposed directions for future development and are not claims of currently implemented functionality.

## 16. Dataset Acknowledgement

This project uses the **Open University Learning Analytics Dataset (OULAD)**.

Please cite the original OULAD dataset publication and comply with its terms of use. If the dataset was obtained from a Kaggle-hosted copy, acknowledge that access location separately where appropriate. Add the verified original bibliographic citation and the exact Kaggle dataset page URL before public release.

## 17. Academic Context

This project was developed as part of an M.Tech. Software Engineering dissertation at **Birla Institute of Technology and Science (BITS) Pilani – Work Integrated Learning Programmes (WILP)**.

- **Dissertation title:** Learning Performance Analysis in Digital Education
- **Proposed framework:** Unified Adaptive Learning Intelligence Framework (UALIF)
- **Course:** SEZG628T – Dissertation / Project Work
- **Programme:** M.Tech. Software Engineering
- **Author:** Ashmita Ghosh

## 18. License

A license has not been specified in the supplied project structure. Before making the repository public, select an appropriate open-source license and add its complete text in a `LICENSE` file.

Until a license is added, do not assume that others have permission to copy, modify, distribute or reuse the repository contents.
"""

out = "/mnt/data/README_UALIF.md"
pypandoc.convert_text(readme, "md", format="md", outputfile=out, extra_args=["--standalone"])
print(f"Created {out}")
