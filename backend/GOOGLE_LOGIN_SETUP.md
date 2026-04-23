# Configuracion Google Login (OAuth + PKCE)

## 1) Crear credenciales OAuth en Google Cloud
- Entra a [Google Cloud Console](https://console.cloud.google.com/).
- Crea o selecciona un proyecto.
- Ve a **APIs & Services > OAuth consent screen** y configura la app.
- Ve a **Credentials > Create Credentials > OAuth client ID**.
- Tipo: **Web application**.
- Agrega este redirect URI:
  - `http://localhost:8000/auth/google/callback`
- Habilita también la API de Drive:
  - En **APIs & Services > Library**
  - Busca **Google Drive API**
  - Haz clic en **Enable**

## 2) Configurar variables de entorno
- Copia `backend/.env.example` a `backend/.env`.
- Completa:
  - `GOOGLE_CLIENT_ID`
  - `GOOGLE_CLIENT_SECRET`
  - `SESSION_SECRET` (texto largo aleatorio)
  - `GEMINI_API_KEY`

## 3) Instalar dependencias y correr
Desde la raiz del proyecto:

```powershell
& ".\.venv\Scripts\python.exe" -m pip install -r "backend\requirements.txt"
& ".\.venv\Scripts\python.exe" "backend\server.py"
```

## 4) Probar
- Abre `http://localhost:8000`.
- Haz clic en **ENTRAR CON GOOGLE**.
- Al volver, deberias ver tu nombre/correo en la barra superior.
- Luego podras usar **GENERAR AHORA**.
- Para Drive:
  - Usa **GUARDAR EN DRIVE** para subir la guia generada.
  - Usa **IMPORTAR DESDE DRIVE** para elegir un archivo reciente.
