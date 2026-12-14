# Laboratorio Actuarial de Salud — Sitio Web Estático y Simulador Monte Carlo

Aplicación web estática sin dependencias externas que integra el artículo técnico en español (*Tarificación de Solvencia y Reaseguro Catastrófico en Fondos Solidarios de Salud*) con un simulador interactivo analítico y Monte Carlo (proceso de Poisson compuesto + Gamma desplazada).

## Archivos

- `index.html` — Tablero interactivo de control de parámetros, tarjetas de indicadores (KPI), 4 paneles visuales, artículo técnico completo con carga directa de ejemplos al simulador y bibliografía académica verificada.
- `styles.css` — Hoja de estilos responsiva para el tablero de simulación y el artículo.
- `simulation.js` — Motor analítico en el navegador (Teorema Central del Límite, expansión de Cornish–Fisher + cuantil discreto de saltos de Poisson, difusión con reservas de Cramér–Lundberg y cota libre de distribución de Cantelli) junto con simulación Monte Carlo plurianual de solvencia devengada y liquidez de caja bajo demoras de reintegro.
- `articulo_tarificacion_actuarial_obras_sociales.md` — Versión independiente del artículo completo en formato Markdown.

## Vista Previa Local

Abra `index.html` directamente en cualquier navegador moderno, o sirva el directorio mediante HTTP local:

```bash
python3 -m http.server 8080 --directory /home/dberns/Projects/obra_social/sitio
```

Luego ingrese a `http://localhost:8080`.
