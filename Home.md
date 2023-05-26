Welcome to the dma2023r wiki!

#PCA
from sklearn.decomposition import PCA

# Tensorflow
import tensorflow as tf
from tensorflow import keras

#Genericas
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
%matplotlib inline
import seaborn as sns
from sklearn.model_selection import train_test_split
from mlxtend.preprocessing import standardize
import math
import cv2

#Limpieza del dataset
#Carga de dataset de imágenes y dataset de nombres

X = np.load('AUSTRAL_MCD_FACE_v2.npy')
y = np.load('AUSTRAL_MCD_FACE_TARGET_v2.npy')

Se eliminan alumnos que ya no cursan la maestria

X = np.delete(X, np.where(y == 'Rodrigo E.jpg'), 0)
y = np.delete(y, np.where(y == 'Rodrigo E.jpg'), 0)

X = np.delete(X, np.where(y == 'Rodrigo G'), 0)
y = np.delete(y, np.where(y == 'Rodrigo G'), 0)

X = np.delete(X, np.where(y == 'Carla'), 0)
y = np.delete(y, np.where(y == 'Carla'), 0)

nombres_y=y
nombres_y
array(['Marcelo T', 'Andres', 'Marcelo T', 'Edu', 'Fernanda', 'Lujan',
       'Nestor', 'Elemir', 'Edu', 'Edu', 'Edu', 'Sebastian', 'Oscar',
       'Joaquin', 'Claudia', 'Joaquin', 'Oscar', 'Sebastian', 'Jiang',
       'Marcelo T', 'Elemir', 'Andres', 'Fernanda', 'Josefina',
       'Marcelo T', 'Elemir', 'Marcelo G', 'Jiang', 'Rodrigo E',
       'Josefina', 'Fernanda', 'Oscar', 'Geronimo', 'Claudia', 'Edu',
       'Geronimo', 'Oscar', 'Fernanda', 'Mai', 'Rodrigo E', 'Jiang',
       'Joaquin', 'Fernanda', 'Hernan', 'Julieta', 'Silvia', 'Edu',
       'Silvia', 'Mai', 'Andres', 'Lujan', 'Claudia', 'Hernan',
       'Fernanda', 'Jiang', 'Joaquin', 'Marcelo T', 'Edu', 'Maribel',
       'Marisa', 'Maribel', 'Fernanda', 'Claudia', 'Mai', 'Rodrigo E',
       'Fernanda', 'Edu', 'Sebastian', 'Maribel', 'Josefina', 'Oscar',
       'Mai', 'Julieta', 'Sebastian', 'Maribel', 'Marisa', 'Andres',
       'Josefina', 'Josefina', 'Elemir', 'Elemir', 'Julieta', 'Julieta',
       'Claudia', 'Ramon', 'Marisa', 'Mai', 'Marcelo T', 'Hernan',
       'Marcelo G', 'Geronimo', 'Rodrigo E', 'Edu', 'Julieta', 'Hernan',
       'Jiang', 'Jiang', 'Mai', 'Josefina', 'Ramon', 'Nestor', 'Edu',
       'Elemir', 'Nestor', 'Andres', 'Ramon', 'Jiang', 'Marcelo T', 'Edu',
       'Marisa', 'Silvia', 'Ramon', 'Edu', 'Lujan', 'Sebastian',
       'Marcelo T', 'Marcelo T', 'Claudia', 'Marcelo T', 'Joaquin',
       'Elemir', 'Julieta', 'Mai', 'Geronimo', 'Geronimo', 'Marcelo T',
       'Joaquin', 'Andres', 'Silvia', 'Marisa', 'Andres', 'Edu', 'Silvia',
       'Silvia', 'Marcelo T', 'Joaquin', 'Hernan', 'Mai', 'Rodrigo E',
       'Joaquin', 'Jiang', 'Lujan', 'Maribel', 'Marcelo G', 'Hernan',
       'Marisa', 'Julieta', 'Marisa', 'Edu', 'Julieta', 'Edu', 'Marisa',
       'Hernan', 'Marcelo G', 'Sebastian', 'Maribel', 'Geronimo',
       'Nestor', 'Josefina', 'Joaquin', 'Oscar', 'Mai', 'Fernanda',
       'Andres', 'Jiang', 'Hernan', 'Andres', 'Fernanda', 'Oscar',
       'Joaquin', 'Marisa', 'Edu', 'Nestor', 'Edu', 'Hernan', 'Jiang',
       'Maribel', 'Oscar', 'Silvia', 'Mai', 'Hernan', 'Hernan', 'Hernan',
       'Hernan', 'Fernanda', 'Mai', 'Nestor', 'Edu', 'Edu', 'Hernan',
       'Marcelo T', 'Josefina', 'Mai', 'Marcelo G', 'Andres', 'Geronimo',
       'Julieta', 'Claudia', 'Julieta', 'Geronimo', 'Sebastian', 'Andres',
       'Marcelo G', 'Edu', 'Geronimo', 'Elemir', 'Andres', 'Ramon',
       'Marcelo G', 'Marcelo T', 'Andres', 'Lujan', 'Jiang', 'Marcelo G',
       'Jiang', 'Jiang', 'Andres', 'Andres', 'Oscar', 'Jiang', 'Edu',
       'Fernanda', 'Fernanda', 'Jiang', 'Andres', 'Oscar', 'Marcelo G',
       'Marcelo T', 'Elemir', 'Lujan', 'Josefina', 'Lujan', 'Hernan',
       'Hernan', 'Claudia', 'Nestor', 'Maribel', 'Elemir', 'Maribel',
       'Edu', 'Maribel', 'Nestor', 'Claudia', 'Hernan', 'Nestor',
       'Josefina', 'Mai', 'Rodrigo E', 'Fernanda', 'Andres', 'Edu', 'Mai',
       'Edu', 'Jiang', 'Jiang', 'Rodrigo E', 'Andres', 'Fernanda',
       'Andres', 'Jiang', 'Josefina', 'Andres', 'Josefina', 'Claudia',
       'Fernanda', 'Fernanda', 'Silvia', 'Andres', 'Julieta', 'Edu',
       'Ramon', 'Sebastian', 'Sebastian', 'Ramon', 'Sebastian', 'Ramon',
       'Claudia', 'Jiang', 'Sebastian', 'Sebastian', 'Fernanda',
       'Geronimo', 'Andres', 'Fernanda', 'Fernanda', 'Sebastian',
       'Geronimo', 'Rodrigo E', 'Edu', 'Marcelo G', 'Lujan', 'Marisa',
       'Edu', 'Nestor', 'Claudia', 'Silvia', 'Ramon', 'Elemir', 'Julieta',
       'Rodrigo E', 'Ramon', 'Elemir', 'Mai', 'Lujan', 'Hernan', 'Lujan',
       'Sebastian', 'Marcelo T'], dtype='<U13')
Obtener los nombres únicos en el arreglo y número de registros a recopilar por cada nombre

nombres_unicos = np.unique(y)  

registros_por_nombre = 10  

resultados = []
resultados2 = []

for nombre in nombres_unicos:
    indices = np.where(y == nombre)[0][:registros_por_nombre]
    registros = y[indices]
    registros2 = X[indices]
    resultados.extend(registros)
    resultados2.extend(registros2)

resultados = np.array(resultados)
y = resultados
X = np.array(resultados2)
# Lista de nombres
nombres = np.unique(y)

# Crear un diccionario para mapear cada nombre a un valor numérico
mapeo_nombres = {nombre: i for i, nombre in enumerate(np.unique(nombres))}

# Crear una matriz de valores numéricos codificados
nombres_codificados = np.array([mapeo_nombres[nombre] for nombre in nombres])

y = np.searchsorted(nombres, y)
# Lista de nombres
nombres = np.unique(y)
nombres
array(['Andres', 'Claudia', 'Edu', 'Elemir', 'Fernanda', 'Geronimo',
       'Hernan', 'Jiang', 'Joaquin', 'Josefina', 'Julieta', 'Lujan',
       'Mai', 'Marcelo G', 'Marcelo T', 'Maribel', 'Marisa', 'Nestor',
       'Oscar', 'Ramon', 'Rodrigo E', 'Sebastian', 'Silvia'], dtype='<U9')
# Crear un diccionario para mapear cada nombre a un valor numérico
mapeo_nombres = {nombre: i for i, nombre in enumerate(np.unique(nombres))}
mapeo_nombres
{'Andres': 0,
 'Claudia': 1,
 'Edu': 2,
 'Elemir': 3,
 'Fernanda': 4,
 'Geronimo': 5,
 'Hernan': 6,
 'Jiang': 7,
 'Joaquin': 8,
 'Josefina': 9,
 'Julieta': 10,
 'Lujan': 11,
 'Mai': 12,
 'Marcelo G': 13,
 'Marcelo T': 14,
 'Maribel': 15,
 'Marisa': 16,
 'Nestor': 17,
 'Oscar': 18,
 'Ramon': 19,
 'Rodrigo E': 20,
 'Sebastian': 21,
 'Silvia': 22}
# Crear una matriz de valores numéricos codificados
nombres_codificados = np.array([mapeo_nombres[nombre] for nombre in nombres])
nombres_codificados
array([ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16,
       17, 18, 19, 20, 21, 22])
y
array(['Andres', 'Andres', 'Andres', 'Andres', 'Andres', 'Andres',
       'Andres', 'Andres', 'Andres', 'Andres', 'Claudia', 'Claudia',
       'Claudia', 'Claudia', 'Claudia', 'Claudia', 'Claudia', 'Claudia',
       'Claudia', 'Claudia', 'Edu', 'Edu', 'Edu', 'Edu', 'Edu', 'Edu',
       'Edu', 'Edu', 'Edu', 'Edu', 'Elemir', 'Elemir', 'Elemir', 'Elemir',
       'Elemir', 'Elemir', 'Elemir', 'Elemir', 'Elemir', 'Elemir',
       'Fernanda', 'Fernanda', 'Fernanda', 'Fernanda', 'Fernanda',
       'Fernanda', 'Fernanda', 'Fernanda', 'Fernanda', 'Fernanda',
       'Geronimo', 'Geronimo', 'Geronimo', 'Geronimo', 'Geronimo',
       'Geronimo', 'Geronimo', 'Geronimo', 'Geronimo', 'Geronimo',
       'Hernan', 'Hernan', 'Hernan', 'Hernan', 'Hernan', 'Hernan',
       'Hernan', 'Hernan', 'Hernan', 'Hernan', 'Jiang', 'Jiang', 'Jiang',
       'Jiang', 'Jiang', 'Jiang', 'Jiang', 'Jiang', 'Jiang', 'Jiang',
       'Joaquin', 'Joaquin', 'Joaquin', 'Joaquin', 'Joaquin', 'Joaquin',
       'Joaquin', 'Joaquin', 'Joaquin', 'Joaquin', 'Josefina', 'Josefina',
       'Josefina', 'Josefina', 'Josefina', 'Josefina', 'Josefina',
       'Josefina', 'Josefina', 'Josefina', 'Julieta', 'Julieta',
       'Julieta', 'Julieta', 'Julieta', 'Julieta', 'Julieta', 'Julieta',
       'Julieta', 'Julieta', 'Lujan', 'Lujan', 'Lujan', 'Lujan', 'Lujan',
       'Lujan', 'Lujan', 'Lujan', 'Lujan', 'Lujan', 'Mai', 'Mai', 'Mai',
       'Mai', 'Mai', 'Mai', 'Mai', 'Mai', 'Mai', 'Mai', 'Marcelo G',
       'Marcelo G', 'Marcelo G', 'Marcelo G', 'Marcelo G', 'Marcelo G',
       'Marcelo G', 'Marcelo G', 'Marcelo G', 'Marcelo G', 'Marcelo T',
       'Marcelo T', 'Marcelo T', 'Marcelo T', 'Marcelo T', 'Marcelo T',
       'Marcelo T', 'Marcelo T', 'Marcelo T', 'Marcelo T', 'Maribel',
       'Maribel', 'Maribel', 'Maribel', 'Maribel', 'Maribel', 'Maribel',
       'Maribel', 'Maribel', 'Maribel', 'Marisa', 'Marisa', 'Marisa',
       'Marisa', 'Marisa', 'Marisa', 'Marisa', 'Marisa', 'Marisa',
       'Marisa', 'Nestor', 'Nestor', 'Nestor', 'Nestor', 'Nestor',
       'Nestor', 'Nestor', 'Nestor', 'Nestor', 'Nestor', 'Oscar', 'Oscar',
       'Oscar', 'Oscar', 'Oscar', 'Oscar', 'Oscar', 'Oscar', 'Oscar',
       'Oscar', 'Ramon', 'Ramon', 'Ramon', 'Ramon', 'Ramon', 'Ramon',
       'Ramon', 'Ramon', 'Ramon', 'Ramon', 'Rodrigo E', 'Rodrigo E',
       'Rodrigo E', 'Rodrigo E', 'Rodrigo E', 'Rodrigo E', 'Rodrigo E',
       'Rodrigo E', 'Rodrigo E', 'Sebastian', 'Sebastian', 'Sebastian',
       'Sebastian', 'Sebastian', 'Sebastian', 'Sebastian', 'Sebastian',
       'Sebastian', 'Sebastian', 'Silvia', 'Silvia', 'Silvia', 'Silvia',
       'Silvia', 'Silvia', 'Silvia', 'Silvia', 'Silvia'], dtype='<U9')
y = np.searchsorted(nombres, y)
y
array([ 0,  0,  0,  0,  0,  0,  0,  0,  0,  0,  1,  1,  1,  1,  1,  1,  1,
        1,  1,  1,  2,  2,  2,  2,  2,  2,  2,  2,  2,  2,  3,  3,  3,  3,
        3,  3,  3,  3,  3,  3,  4,  4,  4,  4,  4,  4,  4,  4,  4,  4,  5,
        5,  5,  5,  5,  5,  5,  5,  5,  5,  6,  6,  6,  6,  6,  6,  6,  6,
        6,  6,  7,  7,  7,  7,  7,  7,  7,  7,  7,  7,  8,  8,  8,  8,  8,
        8,  8,  8,  8,  8,  9,  9,  9,  9,  9,  9,  9,  9,  9,  9, 10, 10,
       10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11, 11,
       11, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13,
       13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15,
       15, 15, 15, 15, 15, 15, 15, 16, 16, 16, 16, 16, 16, 16, 16, 16, 16,
       17, 17, 17, 17, 17, 17, 17, 17, 17, 17, 18, 18, 18, 18, 18, 18, 18,
       18, 18, 18, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 20, 20, 20, 20,
       20, 20, 20, 20, 20, 21, 21, 21, 21, 21, 21, 21, 21, 21, 21, 22, 22,
       22, 22, 22, 22, 22, 22, 22], dtype=int64)
#Armamos set de entrenamiento y test

percentage = 0.3
X_train, X_test, Y_train, Y_test = train_test_split(X, y, stratify=y, test_size=percentage, random_state=42)
targets = y.reshape(-1, 1)

#Imprime los valores únicos y las cantidades de repeticiones del set de entrenamiento

unique, counts = np.unique(Y_train, return_counts=True)
print("Persona|Aparece|")
print("--- | ---|---") 
for i in range(len(unique)):
    print("{} | {} |---".format(unique[i], counts[i]))

#Imprime los valores únicos y las cantidades de repeticiones del set de test

unique, counts = np.unique(Y_test, return_counts=True)
print("Persona|Aparece|")
print("--- | ---|---") 
for i in range(len(unique)):
    print("{} | {} |---".format(unique[i], counts[i]))
#1.PCA
#Vemos las componentes del conjunto en test y train.

print("X_train shape", X_train.shape)
print("Y_train shape", Y_train.shape)
print("X_test shape", X_test.shape)
print("Y_test shape", Y_test.shape)
print("Numero de target", len(np.unique(y)))

print("\nEtiquetas distintas en cada target")
print("Y_train shape", len(np.unique(Y_train)))
print("Y_test shape", len(np.unique(Y_test)))
X_train shape (159, 150, 150)
Y_train shape (159,)
X_test shape (69, 150, 150)
Y_test shape (69,)
Numero de target 23

#Etiquetas distintas en cada target
Y_train shape 23
Y_test shape 23
#Graficamos algunos ejemplos del conjunto dado del set de entrenamiento

# Show dataset.
fig, axes = plt.subplots(3, 4, figsize=(9, 4),
                         subplot_kw={'xticks':[], 'yticks':[]},
                         gridspec_kw=dict(hspace=0.1, wspace=0.1))
for i, ax in enumerate(axes.flat):
    ax.imshow(X_train[i], cmap='bone')