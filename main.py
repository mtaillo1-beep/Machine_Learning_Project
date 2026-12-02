import argparse
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, ConfusionMatrixDisplay, confusion_matrix, RocCurveDisplay, PrecisionRecallDisplay)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
NUM = ['Air temperature [K]', 'Process temperature [K]', 'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
FEATURES = ['Type'] + NUM
TARGET = 'Machine failure'

def save(name):
    plt.tight_layout()
    plt.savefig(OUT / (name + '.png'), dpi=160)
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--eda-only', action='store_true', help='Explore data without fitting models')
    args = parser.parse_args()
    df = pd.read_csv(ROOT / 'ai4i2020.csv')
    X, y = df[FEATURES], df[TARGET]
    if X.isna().any().any() or y.isna().any():
        raise ValueError('Unexpected missing values; inspect data before training.')
    if not set(y.unique()) == {0, 1}:
        raise ValueError('Expected binary target 0/1.')
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    # Explore training rows only to keep test data independent of model design.
    train = X_train.assign(**{TARGET: y_train})
    summary = {'rows': len(df), 'columns': len(df.columns), 'missing_cells': int(df.isna().sum().sum()), 'duplicate_full_rows': int(df.duplicated().sum()), 'duplicate_feature_target_rows': int(df[FEATURES+[TARGET]].duplicated().sum()), 'train_rows': len(train), 'test_rows': len(X_test), 'train_failures': int(y_train.sum()), 'train_normal': int((y_train==0).sum())}
    pd.Series(summary).to_csv(OUT/'data_summary.csv', header=['value'])
    train[NUM].describe().T.to_csv(OUT/'descriptive_statistics.csv')
    train.groupby('Type')[TARGET].agg(['count','sum','mean']).to_csv(OUT/'failure_by_type.csv')
    y_train.value_counts().sort_index().rename(index={0:'Normal',1:'Failure'}).plot.bar(rot=0, title='Training class distribution'); plt.ylabel('Observations'); save('class_distribution')
    train[NUM].hist(figsize=(10,7), bins=25); save('feature_histograms')
    corr = train[NUM+[TARGET]].corr(); corr.to_csv(OUT/'correlations.csv')
    fig, ax = plt.subplots(figsize=(9,7)); im=ax.imshow(corr, vmin=-1,vmax=1,cmap='coolwarm'); ax.set_xticks(range(len(corr)),corr.columns,rotation=40,ha='right'); ax.set_yticks(range(len(corr)),corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)): ax.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center',fontsize=9)
    fig.colorbar(im,ax=ax); save('correlation_heatmap')
    for label, group in train.groupby(TARGET):
        plt.scatter(group[NUM[2]],group[NUM[3]],s=8,alpha=.5,label='Failure' if label else 'Normal')
    plt.xlabel(NUM[2]); plt.ylabel(NUM[3]); plt.legend(); save('speed_torque')
    train.boxplot(column=NUM[4],by=TARGET); plt.suptitle(''); plt.title('Tool wear by failure status'); save('tool_wear')
    print(pd.Series(summary))
    if args.eda_only: return
    models = {'Majority baseline': DummyClassifier(strategy='most_frequent'), 'Logistic Regression': LogisticRegression(max_iter=2000,random_state=42), 'Decision Tree': DecisionTreeClassifier(max_depth=6,min_samples_leaf=5,random_state=42), 'Random Forest': RandomForestClassifier(n_estimators=200,min_samples_leaf=2,random_state=42,n_jobs=-1), 'Weighted Logistic Regression': LogisticRegression(max_iter=2000,class_weight='balanced',random_state=42), 'Weighted Random Forest': RandomForestClassifier(n_estimators=200,min_samples_leaf=2,class_weight='balanced',random_state=42,n_jobs=-1)}
    cv = StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    scoring = ['accuracy','precision','recall','f1','roc_auc','average_precision']
    cv_rows=[]; rows=[]; predictions=pd.DataFrame({'actual':y_test})
    fig_roc, ax_roc=plt.subplots(); fig_pr, ax_pr=plt.subplots()
    for name, model in models.items():
        pre = ColumnTransformer([('numeric', StandardScaler() if 'Logistic' in name else 'passthrough', NUM),('type',OneHotEncoder(handle_unknown='ignore'),['Type'])])
        pipe = Pipeline([('preprocess',pre),('model',model)])
        scores = cross_validate(pipe,X_train,y_train,cv=cv,scoring=scoring,return_train_score=True,error_score='raise')
        cv_rows.append({'model':name, **{f'{k}_{s}':fn(scores[k]) for k in scores if k.startswith(('test_','train_')) for s,fn in [('mean',np.mean),('std',np.std)]}})
        pipe.fit(X_train,y_train)
        pred=pipe.predict(X_test); prob=pipe.predict_proba(X_test)[:,1]
        tn,fp,fn,tp=confusion_matrix(y_test,pred,labels=[0,1]).ravel()
        rows.append(dict(model=name,accuracy=accuracy_score(y_test,pred),precision=precision_score(y_test,pred,zero_division=0),recall=recall_score(y_test,pred,zero_division=0),f1=f1_score(y_test,pred,zero_division=0),roc_auc=roc_auc_score(y_test,prob),average_precision=average_precision_score(y_test,prob),TN=tn,FP=fp,FN=fn,TP=tp))
        predictions[name+'_prediction']=pred; predictions[name+'_probability']=prob
        ConfusionMatrixDisplay.from_predictions(y_test,pred,labels=[0,1],display_labels=['Normal','Failure']); plt.title(name); save('confusion_'+name.replace(' ','_'))
        RocCurveDisplay.from_predictions(y_test,prob,name=name,ax=ax_roc); PrecisionRecallDisplay.from_predictions(y_test,prob,name=name,ax=ax_pr)
        if 'Random Forest' in name:
            importance=pd.Series(model.feature_importances_,index=pipe.named_steps['preprocess'].get_feature_names_out()).sort_values()
            importance.to_csv(OUT/('importance_'+name.replace(' ','_')+'.csv'),header=['importance']); importance.plot.barh(figsize=(8,5)); plt.title(name+' feature importance'); save('importance_'+name.replace(' ','_'))
        print('Finished:',name)
    for fig,filename in [(fig_roc,'roc_curves'),(fig_pr,'precision_recall_curves')]:
        fig.tight_layout(); fig.savefig(OUT/(filename+'.png'),dpi=160); plt.close(fig)
    metrics=pd.DataFrame(rows); metrics.to_csv(OUT/'test_metrics.csv',index=False); pd.DataFrame(cv_rows).to_csv(OUT/'cross_validation.csv',index=False); predictions.to_csv(OUT/'test_predictions.csv',index_label='row_index')
    metrics.set_index('model')[['precision','recall','f1','average_precision']].plot.bar(figsize=(11,6),ylim=(0,1)); plt.xticks(rotation=25,ha='right'); save('model_comparison')
    print(metrics.to_string(index=False))
    shutil.make_archive(str(ROOT/'results'),'zip',OUT)

if __name__ == '__main__': main()
