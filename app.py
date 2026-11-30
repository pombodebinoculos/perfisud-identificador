import os
import shutil
import zipfile
import json
import cv2
import numpy as np
import streamlit as st
from PIL import Image


def preparar_silhuetas():
    if not os.path.exists("silhuetas") and os.path.exists("silhuetas.zip"):
        temp_dir = "_tmp_silhuetas"
        with zipfile.ZipFile("silhuetas.zip", "r") as z:
            z.extractall(temp_dir)

        os.makedirs("silhuetas", exist_ok=True)
        for raiz, _, arquivos in os.walk(temp_dir):
            for arq in arquivos:
                if arq.lower().endswith(".png"):
                    origem = os.path.join(raiz, arq)
                    destino = os.path.join("silhuetas", arq)
                    if not os.path.exists(destino):
                        shutil.move(origem, destino)

        shutil.rmtree(temp_dir, ignore_errors=True)


preparar_silhuetas()

st.set_page_config(
    page_title="Identificador de Perfis - Perfisud",
    layout="wide",
)


def resolver_caminho_imagem(item, pasta_silhuetas="silhuetas"):
    candidatos = []
    if isinstance(item, dict):
        for chave in ("imagem", "arquivo", "silhueta", "caminho", "path", "img"):
            if item.get(chave):
                val = str(item[chave]).replace("\\", "/")
                candidatos.append(val)
                candidatos.append(os.path.join(pasta_silhuetas, os.path.basename(val)))
        codigo = item.get("codigo") or item.get("perfil") or item.get("id")
        if codigo:
            candidatos.append(os.path.join(pasta_silhuetas, f"{codigo}.png"))
    elif isinstance(item, str):
        val = item.replace("\\", "/")
        candidatos.append(val)
        candidatos.append(os.path.join(pasta_silhuetas, os.path.basename(val)))

    for cand in candidatos:
        cand_norm = cand.replace("\\", "/")
        if os.path.isfile(cand_norm) and os.path.getsize(cand_norm) > 0:
            return cand_norm

    if os.path.isdir(pasta_silhuetas):
        nome_alvo = os.path.basename(candidatos[0]).lower() if candidatos else ""
        for raiz, _, arquivos in os.walk(pasta_silhuetas):
            for arq in arquivos:
                if arq.lower().endswith(".png") and (not nome_alvo or arq.lower() == nome_alvo):
                    caminho_full = os.path.join(raiz, arq).replace("\\", "/")
                    if os.path.getsize(caminho_full) > 0:
                        return caminho_full

    return None


def extrair_metadados_item(item, caminho_img):
    base_nome = os.path.splitext(os.path.basename(caminho_img))[0]
    if isinstance(item, dict):
        codigo = (
            item.get("codigo")
            or item.get("cod")
            or item.get("perfil")
            or item.get("referencia")
            or item.get("id")
            or base_nome.split("_")[0]
        )
        descricao = (
            item.get("descricao")
            or item.get("nome")
            or item.get("linha")
            or item.get("titulo")
            or ""
        )
        pagina = item.get("pagina") or item.get("pag") or ""
        return str(codigo), str(descricao), str(pagina), item
    return base_nome.split("_")[0], "", "", {"arquivo": caminho_img}


def extrair_contorno_principal(img_bgr, modo_escuro=True, sensibilidade=127, padding=24):
    if img_bgr is None or img_bgr.size == 0:
        return None, None, None

    cinza = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    cinza_borrado = cv2.GaussianBlur(cinza, (5, 5), 0)

    if modo_escuro:
        _, mascara = cv2.threshold(cinza_borrado, sensibilidade, 255, cv2.THRESH_BINARY_INV)
    else:
        _, mascara = cv2.threshold(cinza_borrado, sensibilidade, 255, cv2.THRESH_BINARY)

    kernel = np.ones((3, 3), np.uint8)
    mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernel, iterations=2)
    mascara = cv2.dilate(mascara, kernel, iterations=1)
    mascara_bordas = cv2.copyMakeBorder(
        mascara, padding, padding, padding, padding, cv2.BORDER_CONSTANT, value=0
    )

    contornos, _ = cv2.findContours(mascara_bordas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return None, mascara_bordas, cinza

    maior_contorno = max(contornos, key=cv2.contourArea)
    area = cv2.contourArea(maior_contorno)
    if area < 25:
        return None, mascara_bordas, cinza

    x, y, w, h = cv2.boundingRect(maior_contorno)
    if h == 0:
        return None, mascara_bordas, cinza

    razao_aspecto = float(w) / float(h)
    normalizado = maior_contorno.astype(np.float32) - np.array([[[float(x), float(y)]]], dtype=np.float32)
    normalizado[:, :, 0] /= float(max(w, 1))
    normalizado[:, :, 1] /= float(max(h, 1))

    return {
        "contorno": maior_contorno,
        "normalizado": normalizado,
        "area": float(area),
        "razao_aspecto": razao_aspecto,
        "bbox": (x, y, w, h),
    }, mascara_bordas, cinza


@st.cache_data(show_spinner="Carregando catálogo e processando silhuetas...")
def carregar_catalogo_e_silhuetas(caminho_json="catalogo.json", pasta_silhuetas="silhuetas"):
    if not os.path.isfile(caminho_json):
        return [], "Arquivo 'catalogo.json' não encontrado na pasta do aplicativo."

    if not os.path.isdir(pasta_silhuetas):
        return [], "Pasta 'silhuetas/' não encontrada no aplicativo."

    try:
        with open(caminho_json, "r", encoding="utf-8") as f:
            dados = json.load(f)
    except Exception as exc:
        return [], f"Erro ao ler 'catalogo.json': {exc}"

    if isinstance(dados, dict):
        for chave in ("perfis", "catalogo", "items", "itens", "dados"):
            if isinstance(dados.get(chave), list):
                itens_brutos = dados[chave]
                break
        else:
            itens_brutos = [v for v in dados.values() if isinstance(v, dict)]
    elif isinstance(dados, list):
        itens_brutos = dados
    else:
        return [], "Formato inesperado dentro de 'catalogo.json'."

    registros = []
    for item in itens_brutos:
        caminho_img = resolver_caminho_imagem(item, pasta_silhuetas=pasta_silhuetas)
        if not caminho_img:
            continue

        img_bgr = cv2.imread(caminho_img)
        feat, _, _ = extrair_contorno_principal(img_bgr, modo_escuro=True, sensibilidade=180)
        if feat is None:
            feat, _, _ = extrair_contorno_principal(img_bgr, modo_escuro=False, sensibilidade=180)
        if feat is None:
            continue

        codigo, descricao, pagina, raw_item = extrair_metadados_item(item, caminho_img)
        registros.append({
            "codigo": codigo,
            "descricao": descricao,
            "pagina": pagina,
            "imagem": caminho_img,
            "contorno": feat["contorno"],
            "normalizado": feat["normalizado"],
            "area": feat["area"],
            "razao_aspecto": feat["razao_aspecto"],
            "raw": raw_item,
        })

    if not registros:
        return [], "Não encontrei imagens válidas na pasta 'silhuetas/' compatíveis com o 'catalogo.json'."

    return registros, None


def calcular_similaridade(consulta_feat, candidatos, peso_forma=0.65, peso_aspecto=0.20, peso_area=0.15):
    resultados = []
    q_cnt = consulta_feat["contorno"]
    q_norm = consulta_feat["normalizado"]
    q_area = max(consulta_feat["area"], 1.0)
    q_ar = max(consulta_feat["razao_aspecto"], 0.01)

    for cand in candidatos:
        dist_raw = cv2.matchShapes(q_cnt, cand["contorno"], cv2.CONTOURS_MATCH_I1, 0.0)
        dist_norm = cv2.matchShapes(q_norm, cand["normalizado"], cv2.CONTOURS_MATCH_I1, 0.0)
        dist_forma = min(dist_raw, dist_norm)

        diff_aspecto = abs(q_ar - max(cand["razao_aspecto"], 0.01)) / max(q_ar, cand["razao_aspecto"], 0.01)
        diff_area = abs(q_area - max(cand["area"], 1.0)) / max(q_area, cand["area"], 1.0)

        custo_total = (
            peso_forma * min(dist_forma, 2.0)
            + peso_aspecto * min(diff_aspecto, 2.0)
            + peso_area * min(diff_area, 2.0)
        )
        score = max(0.0, min(100.0, 100.0 / (1.0 + custo_total * 2.2)))

        resultados.append({
            "codigo": cand["codigo"],
            "descricao": cand["descricao"],
            "pagina": cand["pagina"],
            "imagem": cand["imagem"],
            "score": score,
            "dist_forma": dist_forma,
            "diff_aspecto": diff_aspecto,
            "diff_area": diff_area,
        })

    resultados.sort(key=lambda r: (-r["score"], r["dist_forma"]))
    return resultados


def main():
    st.title("Identificador de Perfis - Perfisud")
    st.caption("Envie uma foto ou use a câmera para comparar o contorno com o catálogo.")

    catalogo, erro_msg = carregar_catalogo_e_silhuetas()
    if erro_msg:
        st.error(erro_msg)
        st.info("Confira se 'catalogo.json' está na raiz e se 'silhuetas/' (ou 'silhuetas.zip') contém as imagens .png.")
        return

    st.success(f"Catálogo carregado com {len(catalogo)} perfis válidos.")

    with st.sidebar:
        st.header("Ajuste de captura")
        modo_escuro = st.toggle("Objeto escuro sobre fundo claro", value=True)
        sensibilidade = st.slider("Limiar de corte (threshold)", min_value=20, max_value=240, value=127, step=1)
        top_n = st.slider("Quantidade de resultados", min_value=3, max_value=15, value=5, step=1)
        filtro_codigo = st.text_input("Filtrar por código (opcional)", value="").strip().upper()

    aba_upload, aba_camera = st.tabs(["Enviar foto / galeria", "Usar câmera"])

    arquivo_imagem = None
    with aba_upload:
        upload_file = st.file_uploader(
            "Escolha uma imagem do perfil",
            type=["png", "jpg", "jpeg", "webp"],
            key="uploader_perfil",
        )
        if upload_file is not None:
            arquivo_imagem = upload_file

    with aba_camera:
        camera_file = st.camera_input("Tire uma foto do corte do perfil", key="camera_perfil")
        if camera_file is not None:
            arquivo_imagem = camera_file

    if arquivo_imagem is None:
        st.info("Envie uma imagem na aba 'Enviar foto / galeria' ou tire uma foto na aba 'Usar câmera'.")
        return

    pil_img = Image.open(arquivo_imagem).convert("RGB")
    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    feat_consulta, mascara, _ = extrair_contorno_principal(
        img_bgr,
        modo_escuro=modo_escuro,
        sensibilidade=sensibilidade,
    )

    col_esq, col_dir = st.columns([1, 1])
    with col_esq:
        st.subheader("Imagem enviada")
        st.image(pil_img, use_container_width=True)

    with col_dir:
        st.subheader("Máscara e contorno detectado")
        if feat_consulta is None:
            st.warning("Não consegui isolar um contorno claro nessa imagem. Ajuste o limiar ou mude o modo claro/escuro na barra lateral.")
            st.image(mascara, clamp=True, use_container_width=True)
            return

        preview_bgr = cv2.cvtColor(mascara, cv2.COLOR_GRAY2BGR)
        cv2.drawContours(preview_bgr, [feat_consulta["contorno"]], -1, (0, 220, 0), 2)
        x, y, w, h = feat_consulta["bbox"]
        cv2.rectangle(preview_bgr, (x, y), (x + w, y + h), (255, 180, 0), 1)
        st.image(cv2.cvtColor(preview_bgr, cv2.COLOR_BGR2RGB), use_container_width=True)

    candidatos_filtrados = catalogo
    if filtro_codigo:
        candidatos_filtrados = [c for c in catalogo if filtro_codigo in c["codigo"].upper()]
        if not candidatos_filtrados:
            st.warning(f"Nenhum perfil encontrado contendo '{filtro_codigo}'. Mostrando todos os perfis.")
            candidatos_filtrados = catalogo

    ranking = calcular_similaridade(feat_consulta, candidatos_filtrados)[:top_n]

    st.subheader("Perfis mais parecidos")
    for idx, item in enumerate(ranking, start=1):
        with st.container(border=True):
            c1, c2 = st.columns([1, 3])
            with c1:
                if os.path.isfile(item["imagem"]):
                    st.image(item["imagem"], use_container_width=True)
            with c2:
                titulo_pag = f" • Pág. {item['pagina']}" if item["pagina"] else ""
                st.markdown(f"**#{idx} — Código `{item['codigo']}`**{titulo_pag}")
                st.write(f"**Similaridade estimada:** {item['score']:.1f}% *(forma: {item['dist_forma']:.3f} | aspecto: {item['diff_aspecto']:.2f} | área: {item['diff_area']:.2f})*")
                if item["descricao"]:
                    st.caption(item["descricao"])


if __name__ == "__main__":
    main()
