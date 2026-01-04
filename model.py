import pandas as pd
from sklearn.preprocessing import LabelEncoder,StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import classification_report,roc_auc_score

df = pd.read_csv("Dataset/Telco-Customer-Churn.csv")

print("Dataset Information:")
print(df.info())

print(df['Churn'].value_counts())

print(df.head())

df['TotalCharges'] = pd.to_numeric(df['TotalCharges'],errors='coerce')
df.fillna({'TotalCharges' : df['TotalCharges'].median()},inplace=True)

label_encoder = LabelEncoder()
for i in df.select_dtypes(include=['object']).columns:
  if i != 'Churn':
    df[i] = label_encoder.fit_transform(df[i])

df['Churn'] = label_encoder.fit_transform(df['Churn'])

scaler = StandardScaler()

num = ['tenure','MonthlyCharges','TotalCharges']
df[num] = scaler.fit_transform(df[num])


x = df.drop(columns=['Churn'])
y = df['Churn']


# x_train,x_test,y_train,y_test = train_test_split(x,y,train_size=0.2,random_state=53)
x_train,x_test,y_train,y_test = train_test_split(x,y,train_size=0.8,random_state=53)

#SMOTE
smote = SMOTE(random_state = 53)
x_train_resmp , y_train_resmp = smote.fit_resample(x_train,y_train)


print("Classes after sampling :")
print(pd.Series(y_train_resmp).value_counts())

#Random Forest

rf_model = RandomForestClassifier(random_state=53)
rf_model.fit(x_train_resmp,y_train_resmp)
y_pred_rf = rf_model.predict(x_test)
roc_auc_rf = roc_auc_score(y_test,rf_model.predict_proba(x_test)[:,1])

#XGBoost
xgb_model = XGBClassifier(eval_metric = 'logloss' ,random_state=53)
xgb_model.fit(x_train_resmp,y_train_resmp)
y_pred_xgb = xgb_model.predict(x_test)
roc_auc_xgb = roc_auc_score(y_test,xgb_model.predict_proba(x_test)[:,1])

#LightGBM
lgb_model = LGBMClassifier(random_state=53)
lgb_model.fit(x_train_resmp,y_train_resmp)
y_pred_lgb = lgb_model.predict(x_test)
roc_auc_lgb = roc_auc_score(y_test,lgb_model.predict_proba(x_test)[:,1])

#report
print("Random Forest Report :\n",classification_report(y_test,y_pred_rf))
print("XGBoost Report :\n",classification_report(y_test,y_pred_xgb))
print("LightGBM Report :\n",classification_report(y_test,y_pred_lgb))


#ROC_AUC
print("ROU_AUC Scores: \n")
print(f"Random Forest :{roc_auc_rf:.2f}")
print(f"XGBoost :{roc_auc_xgb:.2f}")
print(f"LightGBM :{roc_auc_lgb:.2f}")
