| Конфигурация | Переопределения | roc_auc | pr_auc | f1 | precision | recall | accuracy | n_test | Время, с |
|---|---|---|---|---|---|---|---|---|---|
| split-stratified (база) | — | 0.7789 | 0.5745 | 0.4775 | 0.688 | 0.3657 | 0.8103 | 5088 | 20 |
| split-random | data.split=random | 0.7796 | 0.5669 | 0.4693 | 0.6849 | 0.3569 | 0.8048 | 5088 | 20 |
| split-ordered | data.split=ordered | 0.7942 | 0.5869 | 0.4804 | 0.6875 | 0.3692 | 0.8176 | 5088 | 20 |
| random-forest | train.model=random_forest, train.n_estimators=300, train.max_depth=10, train.min_samples_leaf=20 | 0.78 | 0.5715 | 0.4617 | 0.6693 | 0.3524 | 0.8052 | 5088 | 10 |
| logistic-regression | train.model=logistic_regression, train.C=1.0 | 0.7533 | 0.5245 | 0.4166 | 0.6601 | 0.3043 | 0.798 | 5088 | 7 |
