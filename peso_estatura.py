# =====================================================
# EJEMPLO 23: Predicción de NIVEL DE MOTIVACIÓN a partir de NÚMERO DE ASISTENCIAS
# Aprendizaje Supervisado - Regresión Lineal
# =====================================================
print("Christian Garcia Jimenez Nc = 0068")
# 1️⃣ IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 2️⃣ CREAR LOS DATOS (simulamos 20 personas)
# Número de asistencias (entre 5 y 30)
np.random.seed(42)  # Para que los resultados sean siempre iguales
asistencias = np.random.randint(5, 31, 20)

# Nivel de motivación generado con una fórmula + ruido realista (escala 1-10)
# Fórmula base: motivación ≈ 2 + 0.25 * asistencias
motivacion = 2 + 0.25 * asistencias + np.random.normal(0, 0.6, 20)
motivacion = np.clip(motivacion, 1, 10)  # Asegurar que se mantenga en escala 1-10

# Crear tabla (DataFrame)
datos = pd.DataFrame({
    'Numero_Asistencias': asistencias,
    'Nivel_Motivacion': motivacion
})

print("📊 Primeros 5 datos:")
print(datos.head())

# 3️⃣ SEPARAR EN "ENTRENAMIENTO" Y "PRUEBA"
# X = entrada (asistencias), y = salida (motivación)
X = datos[['Numero_Asistencias']]   # debe ser matriz (con doble corchete)
y = datos['Nivel_Motivacion']        # vector

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# test_size=0.2 → 80% para entrenar, 20% para probar

# 4️⃣ ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)   # ¡Aquí el modelo "aprende"!

# 5️⃣ HACER PREDICCIONES
predicciones = modelo.predict(X_test)

# 6️⃣ EVALUAR EL MODELO
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\n🎯 Error cuadrático medio (MSE): {mse:.2f}")
print(f"📈 R² (qué tan bien ajusta, 1 es perfecto): {r2:.3f}")
print(f"📐 Fórmula aprendida: Motivación = {modelo.intercept_:.2f} + {modelo.coef_[0]:.2f} * Asistencias")

# 7️⃣ PREDECIR UN CASO NUEVO
nuevas_asistencias = np.array([[20]])  # persona con 20 asistencias
motivacion_predicha = modelo.predict(nuevas_asistencias)
print(f"\n👤 Para una persona con 20 asistencias, el nivel de motivación predicho es: {motivacion_predicha[0]:.2f} / 10")

# 8️⃣ VISUALIZAR RESULTADOS
plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

# Puntos de entrenamiento (azul) y prueba (rojo)
sns.scatterplot(x=X_train['Numero_Asistencias'], y=y_train,
                color='blue', s=80, label='Entrenamiento')
sns.scatterplot(x=X_test['Numero_Asistencias'], y=y_test,
                color='red', s=80, label='Prueba', marker='X')

# Línea de regresión
x_linea = np.linspace(5, 30, 100).reshape(-1, 1)
y_linea = modelo.predict(x_linea)
plt.plot(x_linea, y_linea, color='green', linewidth=2, label='Línea del modelo')

# Punto de la predicción nueva
plt.scatter(20, motivacion_predicha, color='orange',
            s=150, marker='*', zorder=5, label='Nueva predicción')

plt.title('📊 Predicción de Nivel de Motivación a partir de Asistencias 0068', fontsize=14, fontweight='bold')
plt.xlabel('Número de asistencias 0068')
plt.ylabel('Nivel de motivación (escala 1–10) 0068')
plt.legend()
plt.tight_layout()
plt.show()
print("Christian Garcia Jimenez Nc = 0068")