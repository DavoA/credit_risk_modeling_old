# -*- coding: utf-8 -*-
"""
Կրեդիտային ռիսկի գնահատում — Վերլուծություն, մոդելներ, գրաֆիկներ
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve,
    confusion_matrix,
)
import joblib

from config import FEATURE_NAMES_ARMENIAN

plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 12


def run_analysis(csv_path, target_column, feature_columns, columns_to_drop=None,
                 sample_size=150001, test_size=0.2, log_callback=None):
    def log(msg):
        if log_callback:
            log_callback(msg + "\n")
        else:
            print(msg)

    if columns_to_drop is None:
        columns_to_drop = []

    log("=" * 70)
    log("ՏՎՅԱԼՆԵՐԻ ԲԵՌՆՈՒՄ ԵՎ ՆԱԽԱՊԱՏՐԱՍՏՈՒՄ")
    log("=" * 70)
    try:
        df = pd.read_csv(csv_path)
        log("✓ Տվյալները հաջողությամբ բեռնված են")
    except FileNotFoundError:
        log("✗ Ֆայլը չի գտնվել: " + csv_path)
        return None
    except Exception as e:
        log("✗ Սխալ բեռնման ժամանակ: " + str(e))
        return None

    log(f"Դիտումների քանակ՝ {df.shape[0]}")
    log(f"Սյունակներ՝ {list(df.columns)}")

    for col in columns_to_drop:
        if col in df.columns:
            df = df.drop(col, axis=1)
            log(f"✓ Սյունակը հեռացված է: {col}")

    if target_column not in df.columns:
        log("✗ Թիրախային սյունակը չի գտնվել: " + target_column)
        return None

    if feature_columns is None or len(feature_columns) == 0:
        features = [c for c in df.columns if c != target_column]
        log("✓ Հատկանիշներ՝ բոլոր սյունակները բացի թիրախից")
    else:
        missing = [c for c in feature_columns if c not in df.columns]
        if missing:
            log("✗ Այս սյունակները չկան ֆայլում: " + ", ".join(missing))
            return None
        features = list(feature_columns)

    target = target_column
    X = df[features].copy()
    y = df[target].copy()

    target_dist = y.value_counts()
    if len(target_dist) < 2:
        log("✗ Թիրախային սյունակը պետք է ունենա առնվազն 2 դաս")
        return None
    log(f"\nԴեֆոլտների բաշխում: {target_dist.get(1, 0)} ({target_dist.get(1, 0)/len(df)*100:.1f}%)")
    log(f"Ոչ դեֆոլտներ: {target_dist.get(0, 0)} ({target_dist.get(0, 0)/len(df)*100:.1f}%)")

    if sample_size and sample_size > 0 and len(X) > sample_size:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=sample_size, random_state=42)
        for _, sample_idx in sss.split(X, y):
            X = X.iloc[sample_idx].copy()
            y = y.iloc[sample_idx].copy()
        log(f"✓ Օգտագործվում է {sample_size} տողերի նմուշ")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    log(f"\nՈւսուցանող բազմություն: {X_train.shape[0]} դիտում")
    log(f"Թեստային բազմություն: {X_test.shape[0]} դիտում")

    preprocessor = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', RobustScaler())
    ])
    X_train_preprocessed = preprocessor.fit_transform(X_train)
    X_test_preprocessed = preprocessor.transform(X_test)
    log("✓ Տվյալները նախապատրաստված են")

    feature_name_map = {f: FEATURE_NAMES_ARMENIAN.get(f, f) for f in features}
    metric_name_map = {
        'Accuracy': 'Ճշգրտություն',
        'Precision': 'Հստակություն',
        'Recall': 'Զգայունություն',
        'F1-Score': 'F1 գնահատական',
        'AUC-ROC': 'AUC-ROC'
    }
    model_names_armenian = {
        'Logistic Regression': 'Լոգիստիկ ռեգրեսիա',
        'Random Forest': 'Պատահական անտառ',
        'LightGBM': 'LightGBM'
    }

    log("\n" + "=" * 70)
    log("ՄՈԴԵԼՆԵՐԻ ՈՒՍՈՒՑՈՒՄ")
    log("=" * 70)
    models = {}
    predictions = {}
    probabilities = {}

    try:
        lr_model = LogisticRegression(random_state=42, max_iter=500, class_weight='balanced', solver='lbfgs', C=1.0)
        lr_model.fit(X_train_preprocessed, y_train)
        models['Logistic Regression'] = lr_model
        predictions['Logistic Regression'] = lr_model.predict(X_test_preprocessed)
        probabilities['Logistic Regression'] = lr_model.predict_proba(X_test_preprocessed)[:, 1]
        log("✓ Լոգիստիկ ռեգրեսիա")
    except Exception as e:
        log("✗ Լոգիստիկ ռեգրեսիա: " + str(e))

    try:
        rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1, class_weight='balanced')
        rf_model.fit(X_train_preprocessed, y_train)
        models['Random Forest'] = rf_model
        predictions['Random Forest'] = rf_model.predict(X_test_preprocessed)
        probabilities['Random Forest'] = rf_model.predict_proba(X_test_preprocessed)[:, 1]
        log("✓ Պատահական անտառ")
    except Exception as e:
        log("✗ Պատահական անտառ: " + str(e))

    try:
        lgb_model = lgb.LGBMClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42, n_jobs=-1, class_weight='balanced', verbose=-1)
        lgb_model.fit(X_train_preprocessed, y_train)
        models['LightGBM'] = lgb_model
        predictions['LightGBM'] = lgb_model.predict(X_test_preprocessed)
        probabilities['LightGBM'] = lgb_model.predict_proba(X_test_preprocessed)[:, 1]
        log("✓ LightGBM")
    except Exception as e:
        log("✗ LightGBM: " + str(e))

    if not models:
        log("❌ Ոչ մի մոդել չի հաջողվել ուսուցել")
        return None

    log("\n" + "=" * 70)
    log("ՄՈԴԵԼՆԵՐԻ ԳՆԱՀԱՏՈՒՄ")
    log("=" * 70)
    results = []
    for name in models.keys():
        y_pred = predictions[name]
        y_proba = probabilities[name]
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_proba)
        results.append({
            'Model': name,
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1,
            'AUC-ROC': auc
        })
        log(f"\n--- {model_names_armenian.get(name, name)} ---")
        log(f"  Accuracy: {accuracy:.4f}  Precision: {precision:.4f}  Recall: {recall:.4f}  F1: {f1:.4f}  AUC-ROC: {auc:.4f}")

    results_df = pd.DataFrame(results).set_index('Model')
    results_df_armenian = results_df.copy()
    results_df_armenian.columns = [metric_name_map.get(c, c) for c in results_df_armenian.columns]
    results_df_armenian.index = [model_names_armenian.get(i, i) for i in results_df_armenian.index]

    # Արդյունքները պահել առանձին պահպանակում (ոչ պրոյեկտի արմատում)
    _project_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(_project_dir, "output")
    os.makedirs(output_dir, exist_ok=True)
    log("\n✓ Գրաֆիկները պահպանվում են...")

    # Մետրիկների համեմատություն
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('ՄՈԴԵԼՆԵՐԻ ՀԱՄԵՄԱՏԱԿԱՆ ՎԵՐԼՈՒԾՈՒԹՅՈՒՆ', fontsize=16, y=1.02)
    metrics_to_plot = ['Ճշգրտություն', 'Հստակություն', 'Զգայունություն', 'F1 գնահատական']
    for idx, metric in enumerate(metrics_to_plot):
        if metric not in results_df_armenian.columns:
            continue
        ax = axes[idx // 2, idx % 2]
        results_df_armenian[metric].plot(kind='bar', ax=ax, color=['#2563eb', '#059669', '#dc2626'][:len(results_df_armenian)])
        ax.set_title(metric, fontsize=12)
        ax.set_ylabel(metric, fontsize=11)
        ax.set_ylim([0, 1.08])
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0, ha='center', fontsize=10)
        for i, v in enumerate(results_df_armenian[metric]):
            ax.text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom', fontsize=10)
    plt.tight_layout(pad=1.5, h_pad=2.0, w_pad=1.5)
    plt.savefig(os.path.join(output_dir, 'model_metrics_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # ROC կորեր
    plt.figure(figsize=(10, 8))
    colors = ['#2563eb', '#059669', '#dc2626']
    for name, color in zip(models.keys(), colors):
        if name in probabilities:
            fpr, tpr, _ = roc_curve(y_test, probabilities[name])
            auc_val = results_df.loc[name, 'AUC-ROC']
            armenian_name = model_names_armenian.get(name, name)
            plt.plot(fpr, tpr, color=color, lw=2, label=f'{armenian_name} (AUC = {auc_val:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Սխալ դրականների հարաբերակցություն', fontsize=12)
    plt.ylabel('Ճիշտ դրականների հարաբերակցություն', fontsize=12)
    plt.title('ROC կորեր — Մոդելների համեմատություն', fontsize=14)
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'roc_curves.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # Confusion matrices
    n_models = len(models)
    if n_models <= 2:
        fig, axes_flat = plt.subplots(1, max(1, n_models), figsize=(5 * max(1, n_models), 5))
        if n_models == 1:
            axes_flat = [axes_flat]
        axes_grid = [axes_flat]
    else:
        fig, axes_grid = plt.subplots(2, 2, figsize=(11, 10))
        axes_grid[1, 1].set_visible(False)
    model_list = list(models.keys())
    for idx, name in enumerate(model_list):
        if n_models <= 2:
            ax = axes_grid[0][idx]
        else:
            row, col = idx // 2, idx % 2
            ax = axes_grid[row, col]
        cm = confusion_matrix(y_test, predictions[name])
        armenian_name = model_names_armenian.get(name, name)
        ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        ax.set_title(f'Խառնաշփոթությունների մատրից — {armenian_name}', fontsize=12)
        thresh = cm.max() / 2.
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                ax.text(j, i, format(cm[i, j], 'd'), ha="center", va="center",
                       color="white" if cm[i, j] > thresh else "black", fontsize=14)
        ax.set_ylabel('Իրական', fontsize=11)
        ax.set_xlabel('Կանխատեսված', fontsize=11)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(['Ոչ դեֆոլտ', 'Դեֆոլտ'], fontsize=10)
        ax.set_yticklabels(['Ոչ դեֆոլտ', 'Դեֆոլտ'], fontsize=10)
    plt.tight_layout(pad=1.5)
    plt.savefig(os.path.join(output_dir, 'confusion_matrices.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # Հատկանիշների կարևորություն
    for name, model in models.items():
        if hasattr(model, 'feature_importances_'):
            armenian_name = model_names_armenian.get(name, name)
            importances = model.feature_importances_
            importance_df = pd.DataFrame({
                'Հատկանիշ': [feature_name_map.get(f, f) for f in features],
                'Կարևորություն': importances
            }).sort_values('Կարևորություն', ascending=False)
            n_show = min(10, len(importance_df))
            fig, ax = plt.subplots(figsize=(11, max(5, n_show * 0.55)))
            y_pos = range(n_show)
            ax.barh(y_pos, importance_df['Կարևորություն'].head(n_show)[::-1], color='#2563eb', alpha=0.85)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(importance_df['Հատկանիշ'].head(n_show)[::-1], fontsize=10, ha='right')
            ax.set_xlabel('Կարևորություն', fontsize=12)
            ax.set_title(f'Top {n_show} հատկանիշների կարևորությունը — {armenian_name}', fontsize=13)
            ax.grid(True, alpha=0.3, axis='x')
            plt.tight_layout(pad=1.2)
            plt.subplots_adjust(left=0.35)
            safe_name = armenian_name.replace(" ", "_")
            plt.savefig(os.path.join(output_dir, f'feature_importance_{safe_name}.png'), dpi=150, bbox_inches='tight')
            plt.close()

    best_model_idx = results_df_armenian['AUC-ROC'].idxmax()
    inverse_name_map = {v: k for k, v in model_names_armenian.items()}
    best_model_eng = inverse_name_map.get(best_model_idx, best_model_idx)
    best_model = models[best_model_eng]
    joblib.dump(best_model, os.path.join(output_dir, 'best_credit_risk_model.pkl'))
    joblib.dump(preprocessor, os.path.join(output_dir, 'preprocessor.pkl'))
    joblib.dump({'features': features, 'target': target}, os.path.join(output_dir, 'model_config.pkl'))

    log("\n" + "=" * 70)
    log("ԱՇԽԱՏԱՆՔԸ ՀԱՋՈՂՈՒԹՅԱՄԲ ԱՎԱՐՏՎԵՑ")
    log("=" * 70)
    log(f"Լավագույն մոդել (AUC-ROC): {best_model_idx}")
    log(f"Գրաֆիկներ և մոդելներ պահպանված են: {output_dir}")
    return {'models': models, 'results_df': results_df_armenian, 'preprocessor': preprocessor, 'features': features, 'output_dir': output_dir}
