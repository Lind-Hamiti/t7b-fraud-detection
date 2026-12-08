# Draft message to the T7-A and T7-C groups (copy the lecturer)

**Subject:** T7 fraud platform – data contracts from T7-B (please review by 16 Dec)

Hi T7-A and T7-C,

We are the T7-B group (Arlind Hamiti, Arvin Braho). So that nobody has to wait for anybody, we wrote down
the two interfaces that touch our part and built stand-ins for them, as the course rules suggest:

1. **T7-A → T7-B** (`contracts/t7a_to_t7b_features.md`): a Delta table `transactions` and a Delta table
   `features` with 36 point-in-time features per transaction (payer and receiver windows of 1 h, 24 h and 7 d),
   partitioned by day, labels with a delay of 1–3 days. Machine-readable schema: `contracts/schemas/features_v1.json`.
2. **T7-B → T7-C** (`contracts/t7b_to_t7c_model.md`): our model is in the MLflow registry as
   `models:/t7b-fraud-detector@champion` (pyfunc, no Spark needed). Input: the feature columns above. Output:
   `fraud_score` and `decision` (approve / review / block) with cost-based thresholds. One transaction is scored in
   a few milliseconds.

Repository: https://github.com/Lind-Hamiti/t7b-fraud-detection

Could you tell us by **Wednesday 16 December** whether the contracts work for you, or what you would change
(a pull request on the contract file is perfect)? T7-A: if you can share a sample of your feature table by
18 December, we will train on it. If we don't hear back, we continue with our stand-ins and say so in our report.

Thanks,
Arlind and Arvin (T7-B)
