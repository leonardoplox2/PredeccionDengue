import pandas as pd
import numpy as np
import requests
import io

print("Descargando dataset de Titanic...")
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
response = requests.get(url)
if response.status_code != 200:
    raise Exception(f"No se pudo descargar el dataset. Status code: {response.status_code}")

df_orig = pd.read_csv(io.StringIO(response.text))

print("Procesando datos...")
df = pd.DataFrame()
df['survived'] = df_orig['Survived']
df['sex'] = df_orig['Sex']

# Rellenar edades faltantes con la mediana
median_age = df_orig['Age'].median()
df['age'] = df_orig['Age'].fillna(median_age)

df['n_siblings_spouses'] = df_orig['SibSp'].astype(float)
df['parch'] = df_orig['Parch'].astype(float)
df['fare'] = df_orig['Fare'].astype(float)

# Mapear Pclass a First, Second, Third
class_map = {1: 'First', 2: 'Second', 3: 'Third'}
df['class'] = df_orig['Pclass'].map(class_map)

# Extraer deck (primera letra de Cabin)
df['deck'] = df_orig['Cabin'].apply(lambda x: str(x)[0] if pd.notna(x) and str(x) != '' else 'unknown')

# Mapear Embarked a Southampton, Cherbourg, Queenstown
embark_map = {'S': 'Southampton', 'C': 'Cherbourg', 'Q': 'Queenstown'}
df['embark_town'] = df_orig['Embarked'].map(embark_map).fillna('unknown')

# Calcular alone (y/n)
df['alone'] = np.where((df_orig['SibSp'] + df_orig['Parch']) == 0, 'y', 'n')

# Guardar a train.csv
df.to_csv("train.csv", index=False)
print("train.csv generado correctamente con", len(df), "registros.")
