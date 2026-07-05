import pyvista as pv
import numpy as np

# --- 1. CARGAR MALLA ---
mesh = pv.read('../models/Aqua+(B)_n_plate.stl')
mesh = mesh.compute_cell_sizes()

areas = mesh['Area']
normales = mesh.face_normals
centros = mesh.cell_centers().points

# --- 2. LÓGICA DE UNIFICACIÓN (Tu idea implementada) ---
caras_agrupadas = {}

for i in range(mesh.n_faces):
    n = normales[i]
    c = centros[i]
    a = areas[i]

    # Calcular la distancia del plano al origen
    d = np.dot(c, n)

    # Redondear a 4 decimales para ignorar micro-errores del STL o CAD
    tolerancia = 4
    clave_plano = (
        np.round(n[0], tolerancia),
        np.round(n[1], tolerancia),
        np.round(n[2], tolerancia),
        np.round(d, tolerancia)
    )

    # Si es la primera vez que vemos este plano, lo creamos
    if clave_plano not in caras_agrupadas:
        caras_agrupadas[clave_plano] = {
            'normal': n,
            'area_total': a,
            'centro_ponderado': c * a  # Multiplicamos por el área para hacer un promedio ponderado
        }
    # Si el plano ya existe, le sumamos el área y el centro ponderado de este triángulo
    else:
        caras_agrupadas[clave_plano]['area_total'] += a
        caras_agrupadas[clave_plano]['centro_ponderado'] += c * a

# --- 3. EXTRAER LOS DATOS DE LAS PLACAS UNIFICADAS ---
centros_unificados = []
normales_unificadas = []
areas_unificadas = []

for clave, datos in caras_agrupadas.items():
    area_total = datos['area_total']

    # El centro final de la cara unificada es la suma ponderada dividida por el área total
    centro_final = datos['centro_ponderado'] / area_total

    centros_unificados.append(centro_final)
    normales_unificadas.append(datos['normal'])
    areas_unificadas.append(area_total)

# Convertir listas a arrays de numpy para PyVista
centros_unificados = np.array(centros_unificados)
normales_unificadas = np.array(normales_unificadas)

print("--- Resultados de Unificación ---")
print(f"Triángulos originales en el STL: {mesh.n_faces}")
print(f"Caras planas (Placas) consolidadas: {len(centros_unificados)}")

# --- 4. VISUALIZACIÓN ---
plotter = pv.Plotter(window_size=[1024, 768], title="Satélite Aqua - Placas Unificadas")

# Malla translúcida de fondo para referencia
plotter.add_mesh(mesh, color='white', opacity=0.3, show_edges=True, edge_color='#dddddd')

# Añadir un punto rojo en el centro de masa de cada placa unificada
plotter.add_points(centros_unificados, color='red', point_size=8, label='Centros de Placa')

# Añadir LA ÚNICA flecha negra por cada placa unificada
# (Ajusta 'mag' si se ven muy pequeñas o grandes)
plotter.add_arrows(centros_unificados, normales_unificadas, mag=0.5, color='black', label='Normales Unificadas')

plotter.add_text(f"Placas N-Plate Totales: {len(centros_unificados)}", position='upper_left', font_size=12)
plotter.add_legend()
plotter.show_axes()
plotter.show()