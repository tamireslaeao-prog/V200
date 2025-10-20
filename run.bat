@echo off
chcp 65001 >nul
cls
echo ============================================================
echo   USB IA CREATOR V2 - SISTEMA DE TREINAMENTO DE MODELOS
echo ============================================================
echo.

REM Verificar Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERRO] Python nao encontrado!
    echo Execute install.bat primeiro para instalar dependencias.
    pause
    exit /b 1
)

echo [OK] Python encontrado
echo.

REM Criar diretorios necessarios
echo [*] Verificando diretorios...
if not exist logs mkdir logs
if not exist modelos mkdir modelos
if not exist dados mkdir dados
if not exist checkpoints mkdir checkpoints
if not exist temp_lora_adapter mkdir temp_lora_adapter
if not exist backups mkdir backups
if not exist config mkdir config
echo [OK] Diretorios verificados
echo.

REM Verificar dependencias principais
echo [*] Verificando dependencias...
python -c "import flask, torch, transformers" >nul 2>&1
if errorlevel 1 (
    echo [AVISO] Algumas dependencias podem estar faltando.
    echo Execute install.bat para instalar todas as dependencias.
    echo.
    timeout /t 3 >nul
)

echo [OK] Dependencias basicas verificadas
echo.

REM Definir variaveis de ambiente
set PYTHONPATH=%CD%
set FLASK_ENV=production

echo ============================================================
echo   INICIANDO SERVIDOR WEB
echo ============================================================
echo.
echo [WEB] Interface local: http://127.0.0.1:12000
echo [WEB] Rede local: http://0.0.0.0:12000
echo.
echo [FUNCIONALIDADES]
echo   - Criacao de modelos USBABC do zero
echo   - Upload e carregamento universal de modelos (.gguf, .safetensors, .bin, .pt, .zip)
echo   - Treinamento LoRA otimizado
echo   - Quantizacao GGUF
echo   - Web scraping inteligente
echo   - Chat com modelos treinados
echo   - Conversao entre formatos
echo.
echo [CTRL+C] para parar o servidor
echo ============================================================
echo.

REM Iniciar sistema
python app.py

echo.
echo ============================================================
echo Sistema finalizado
echo ============================================================
pause