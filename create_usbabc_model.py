#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Criador de Modelos USBABC
Sistema para criar modelos USBABC do zero com configurações personalizadas
"""

import os
import json
import torch
import logging
import datetime
import zipfile
import shutil
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, processors

from configuration_usbabc import USBABCConfig
from modeling_usbabc import USBABCForCausalLM

logger = logging.getLogger(__name__)


def create_model_zip(model_path: str, zip_path: str = None) -> str:
    """
    Cria um arquivo ZIP contendo todos os arquivos do modelo
    
    Args:
        model_path: Caminho para o diretório do modelo
        zip_path: Caminho de saída do ZIP (opcional)
    
    Returns:
        Caminho do arquivo ZIP criado
    """
    try:
        if not os.path.isdir(model_path):
            raise ValueError(f"Caminho do modelo não é um diretório: {model_path}")
        
        # Define o nome do ZIP se não fornecido
        if zip_path is None:
            model_name = os.path.basename(model_path)
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            zip_path = os.path.join(os.path.dirname(model_path), f"{model_name}_{timestamp}.zip")
        
        logger.info(f"🗜️ Criando ZIP do modelo: {zip_path}")
        
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as zipf:
            # Adiciona todos os arquivos do modelo
            for root, dirs, files in os.walk(model_path):
                for file in files:
                    file_path = os.path.join(root, file)
                    # Caminho relativo dentro do ZIP
                    arcname = os.path.relpath(file_path, os.path.dirname(model_path))
                    zipf.write(file_path, arcname)
                    logger.info(f"  ✓ Adicionado: {arcname}")
            
            # Incorpora dados de treinamento train.json
            # Buscar train.json no diretório correto
            current_dir = os.path.dirname(os.path.abspath(__file__))
            train_json_path = os.path.join(current_dir, "dados", "train.json")
            
            if os.path.exists(train_json_path):
                zipf.write(train_json_path, "train.json")
                logger.info(f"  ✅ Dados de treinamento incorporados: train.json")
                logger.info(f"  📁 Origem: {train_json_path}")
            else:
                # Tentar caminho alternativo
                alt_train_json_path = "dados/train.json"
                if os.path.exists(alt_train_json_path):
                    zipf.write(alt_train_json_path, "train.json")
                    logger.info(f"  ✅ Dados de treinamento incorporados: train.json")
                    logger.info(f"  📁 Origem: {alt_train_json_path}")
                else:
                    logger.warning(f"  ⚠️ Arquivo train.json não encontrado em: {train_json_path}")
                    logger.warning(f"  ⚠️ Também não encontrado em: {alt_train_json_path}")
            
            # Adiciona metadados do ZIP
            metadata = {
                "created_at": datetime.datetime.now().isoformat(),
                "model_name": os.path.basename(model_path),
                "model_type": "USBABC",
                "version": "1.0",
                "files_count": len(zipf.namelist()),
                "description": "Modelo USBABC completo com todos os arquivos necessários e dados de treinamento incorporados",
                "includes_training_data": os.path.exists(train_json_path)
            }
            
            zipf.writestr("model_metadata.json", json.dumps(metadata, indent=2, ensure_ascii=False))
        
        zip_size_mb = os.path.getsize(zip_path) / (1024 * 1024)
        logger.info(f"✅ ZIP criado com sucesso: {zip_path}")
        logger.info(f"📦 Tamanho do ZIP: {zip_size_mb:.2f} MB")
        
        return zip_path
        
    except Exception as e:
        logger.error(f"❌ Erro ao criar ZIP: {e}")
        raise

def extract_model_zip(zip_path: str, extract_to: str = None) -> str:
    """
    Extrai um arquivo ZIP de modelo

    Args:
        zip_path: Caminho do arquivo ZIP
        extract_to: Diretório de destino (opcional)

    Returns:
        Caminho do modelo extraído
    """
    try:
        if not os.path.isfile(zip_path):
            raise ValueError(f"Arquivo ZIP não encontrado: {zip_path}")

        # Define o diretório de extração se não fornecido
        if extract_to is None:
            extract_to = os.path.dirname(zip_path)

        logger.info(f"📦 Extraindo modelo do ZIP: {zip_path}")

        with zipfile.ZipFile(zip_path, 'r') as zipf:
            # Verifica se é um ZIP de modelo válido
            if "model_metadata.json" in zipf.namelist():
                metadata_content = zipf.read("model_metadata.json").decode('utf-8')
                metadata = json.loads(metadata_content)
                logger.info(f"📋 Modelo: {metadata.get('model_name', 'Desconhecido')}")
                logger.info(f"📋 Tipo: {metadata.get('model_type', 'Desconhecido')}")
                logger.info(f"📋 Versão: {metadata.get('version', 'Desconhecida')}")

            # Extrai todos os arquivos manualmente para evitar problemas com caracteres especiais
            extracted_files = zipf.namelist()
            model_dirs = set()

            for file_info in zipf.infolist():
                file_path = file_info.filename

                # Normaliza o caminho para o sistema operacional atual
                normalized_path = os.path.normpath(os.path.join(extract_to, file_path))

                # Cria diretórios se necessário
                if file_path.endswith('/'):
                    os.makedirs(normalized_path, exist_ok=True)
                    continue

                # Cria diretório pai se não existir
                parent_dir = os.path.dirname(normalized_path)
                if parent_dir:
                    os.makedirs(parent_dir, exist_ok=True)

                # Extrai o arquivo
                with zipf.open(file_info) as source, open(normalized_path, 'wb') as target:
                    shutil.copyfileobj(source, target)

                # Adiciona o diretório raiz à lista
                if "/" in file_path or "\\" in file_path:
                    model_dir = file_path.replace('\\', '/').split('/')[0]
                    model_dirs.add(model_dir)

            if model_dirs:
                model_path = os.path.join(extract_to, list(model_dirs)[0])
            else:
                model_path = extract_to

        logger.info(f"✅ Modelo extraído para: {model_path}")
        return model_path

    except Exception as e:
        logger.error(f"❌ Erro ao extrair ZIP: {e}")
        raise


def convert_to_gguf(model_path: str) -> Optional[str]:
    """
    Converte um modelo HuggingFace para formato GGUF usando a biblioteca gguf

    Args:
        model_path: Caminho do modelo HuggingFace

    Returns:
        Caminho do arquivo GGUF criado ou None se falhar
    """
    try:
        import gguf
        import torch
        from pathlib import Path
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import numpy as np

        logger.info(f"🔧 Iniciando conversão para GGUF: {model_path}")

        # Validar caminho
        model_path = Path(model_path)
        if not model_path.exists():
            logger.error(f"❌ Modelo não encontrado: {model_path}")
            return None

        gguf_path = model_path.parent / f"{model_path.name}.gguf"
        
        # Carregar modelo e tokenizer
        logger.info("📦 Carregando modelo e tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        model = AutoModelForCausalLM.from_pretrained(str(model_path), torch_dtype=torch.float16)
        
        # Criar arquivo GGUF
        logger.info("🔧 Criando arquivo GGUF...")
        gguf_writer = gguf.GGUFWriter(str(gguf_path), "llama")
        
        # Adicionar metadados
        gguf_writer.add_name("USBABC-Model")
        gguf_writer.add_description("Modelo USBABC criado profissionalmente")
        # Arquitetura já definida no construtor, não duplicar
        gguf_writer.add_context_length(2048)
        gguf_writer.add_embedding_length(model.config.hidden_size)
        gguf_writer.add_block_count(model.config.num_hidden_layers)
        gguf_writer.add_feed_forward_length(model.config.intermediate_size)
        gguf_writer.add_head_count(model.config.num_attention_heads)
        gguf_writer.add_head_count_kv(getattr(model.config, 'num_key_value_heads', model.config.num_attention_heads))
        gguf_writer.add_layer_norm_rms_eps(model.config.rms_norm_eps)
        gguf_writer.add_rope_freq_base(getattr(model.config, 'rope_theta', 10000.0))
        
        # Adicionar vocabulário
        logger.info("📝 Adicionando vocabulário...")
        vocab = tokenizer.get_vocab()
        tokens = []
        scores = []
        for token, token_id in sorted(vocab.items(), key=lambda x: x[1]):
            tokens.append(token.encode('utf-8'))
            scores.append(0.0)  # Score padrão
        
        gguf_writer.add_tokenizer_model("llama")
        gguf_writer.add_token_list(tokens)
        gguf_writer.add_token_scores(scores)
        
        # Adicionar tokens especiais
        if tokenizer.bos_token_id is not None:
            gguf_writer.add_bos_token_id(tokenizer.bos_token_id)
        if tokenizer.eos_token_id is not None:
            gguf_writer.add_eos_token_id(tokenizer.eos_token_id)
        if tokenizer.unk_token_id is not None:
            gguf_writer.add_unk_token_id(tokenizer.unk_token_id)
        if tokenizer.pad_token_id is not None:
            gguf_writer.add_pad_token_id(tokenizer.pad_token_id)
        
        # Converter e adicionar tensores do modelo
        logger.info("🔧 Convertendo tensores do modelo...")
        state_dict = model.state_dict()
        
        for name, tensor in state_dict.items():
            # Converter tensor para numpy
            if tensor.dtype == torch.bfloat16:
                tensor = tensor.to(torch.float16)
            
            numpy_tensor = tensor.detach().cpu().numpy()
            
            # Mapear nomes dos tensores para formato GGUF
            gguf_name = name.replace("model.", "")
            gguf_name = gguf_name.replace("layers.", "blk.")
            gguf_name = gguf_name.replace("self_attn.", "attn_")
            gguf_name = gguf_name.replace("mlp.", "ffn_")
            gguf_name = gguf_name.replace("input_layernorm", "attn_norm")
            gguf_name = gguf_name.replace("post_attention_layernorm", "ffn_norm")
            gguf_name = gguf_name.replace("q_proj", "q")
            gguf_name = gguf_name.replace("k_proj", "k")
            gguf_name = gguf_name.replace("v_proj", "v")
            gguf_name = gguf_name.replace("o_proj", "wo")
            gguf_name = gguf_name.replace("gate_proj", "w1")
            gguf_name = gguf_name.replace("up_proj", "w3")
            gguf_name = gguf_name.replace("down_proj", "w2")
            gguf_name = gguf_name.replace("embed_tokens", "token_embd")
            gguf_name = gguf_name.replace("norm", "output_norm")
            gguf_name = gguf_name.replace("lm_head", "output")
            
            logger.info(f"  ✓ Adicionando tensor: {gguf_name} {numpy_tensor.shape}")
            gguf_writer.add_tensor(gguf_name, numpy_tensor)
        
        # Finalizar arquivo
        logger.info("💾 Finalizando arquivo GGUF...")
        gguf_writer.write_header_to_file()
        gguf_writer.write_kv_data_to_file()
        gguf_writer.write_tensors_to_file()
        gguf_writer.close()
        
        logger.info(f"✅ Conversão GGUF concluída: {gguf_path}")
        return str(gguf_path)
            
    except Exception as e:
        logger.error(f"❌ Erro ao converter para GGUF: {e}")
        return None


def create_model_zip_with_gguf(model_path: str, gguf_path: str) -> str:
    """
    Cria um arquivo ZIP do modelo incluindo o arquivo GGUF em vez de SafeTensors
    
    Args:
        model_path: Caminho do diretório do modelo
        gguf_path: Caminho do arquivo GGUF
        
    Returns:
        Caminho do arquivo ZIP criado
    """
    try:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = os.path.basename(model_path)
        zip_filename = f"{model_name}_{timestamp}.zip"
        zip_path = os.path.join(os.path.dirname(model_path), zip_filename)
        
        logger.info(f"🗜️ Criando ZIP do modelo GGUF: {zip_path}")
        
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            # Adiciona todos os arquivos do modelo EXCETO model.safetensors
            for root, dirs, files in os.walk(model_path):
                for file in files:
                    if file == "model.safetensors":
                        continue  # Pula o SafeTensors
                    
                    file_path = os.path.join(root, file)
                    arcname = os.path.relpath(file_path, os.path.dirname(model_path))
                    zipf.write(file_path, arcname)
                    logger.info(f"  ✓ Adicionado: {arcname}")
            
            # Adiciona o arquivo GGUF
            gguf_name = os.path.basename(gguf_path)
            model_dir_name = os.path.basename(model_path)
            gguf_arcname = f"{model_dir_name}/{gguf_name}"
            zipf.write(gguf_path, gguf_arcname)
            logger.info(f"  ✓ Adicionado GGUF: {gguf_arcname}")
            
            # Adiciona train.json se existir
            train_json_path = os.path.join(model_path, "train.json")
            if not os.path.exists(train_json_path):
                # Tenta o caminho alternativo
                alt_train_json_path = "dados/train.json"
                if os.path.exists(alt_train_json_path):
                    zipf.write(alt_train_json_path, "train.json")
                    logger.info(f"  ✅ Dados de treinamento incorporados: train.json")
                    logger.info(f"  📁 Origem: {alt_train_json_path}")
                else:
                    logger.warning(f"  ⚠️ Arquivo train.json não encontrado em: {train_json_path}")
                    logger.warning(f"  ⚠️ Também não encontrado em: {alt_train_json_path}")
            
            # Adiciona metadados do ZIP
            metadata = {
                "created_at": datetime.datetime.now().isoformat(),
                "model_name": os.path.basename(model_path),
                "model_type": "USBABC-GGUF",
                "format": "GGUF",
                "version": "1.0",
                "files_count": len(zipf.namelist()),
                "description": "Modelo USBABC em formato GGUF com todos os arquivos necessários e dados de treinamento incorporados",
                "includes_training_data": os.path.exists(train_json_path) or os.path.exists("dados/train.json")
            }
            
            zipf.writestr("model_metadata.json", json.dumps(metadata, indent=2, ensure_ascii=False))
        
        zip_size_mb = os.path.getsize(zip_path) / (1024 * 1024)
        logger.info(f"✅ ZIP GGUF criado com sucesso: {zip_path}")
        logger.info(f"📦 Tamanho do ZIP: {zip_size_mb:.2f} MB")
        
        return zip_path
        
    except Exception as e:
        logger.error(f"❌ Erro ao criar ZIP GGUF: {e}")
        raise


def add_gguf_to_zip(zip_path: str, gguf_path: str):
    """
    Adiciona um arquivo GGUF a um ZIP existente
    
    Args:
        zip_path: Caminho do arquivo ZIP
        gguf_path: Caminho do arquivo GGUF
    """
    try:
        import tempfile
        import shutil
        
        # Criar diretório temporário
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_zip = os.path.join(temp_dir, "temp.zip")
            
            # Copiar ZIP original
            shutil.copy2(zip_path, temp_zip)
            
            # Adicionar GGUF ao ZIP
            with zipfile.ZipFile(temp_zip, 'a', zipfile.ZIP_DEFLATED) as zipf:
                gguf_name = os.path.basename(gguf_path)
                zipf.write(gguf_path, gguf_name)
                logger.info(f"  ✓ GGUF adicionado ao ZIP: {gguf_name}")
            
            # Substituir ZIP original
            shutil.move(temp_zip, zip_path)
            logger.info("✅ ZIP atualizado com arquivo GGUF")
            
    except Exception as e:
        logger.error(f"❌ Erro ao adicionar GGUF ao ZIP: {e}")


def create_portuguese_tokenizer(vocab_size: int = 32000) -> PreTrainedTokenizerFast:
    """
    Cria um tokenizer otimizado para português brasileiro
    
    Args:
        vocab_size: Tamanho do vocabulário
        
    Returns:
        PreTrainedTokenizerFast: Tokenizer configurado
    """
    logger.info(f"🔧 Criando tokenizer português com vocab_size={vocab_size}")
    
    # Criar tokenizer BPE com unk_token
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    
    # Configurar normalização
    from tokenizers import normalizers
    tokenizer.normalizer = normalizers.Sequence([
        normalizers.NFD(),
        normalizers.StripAccents()
    ])
    
    # Configurar pré-processamento
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    
    # Configurar pós-processamento
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)
    
    # Texto expandido em português
    portuguese_text = """
    O Brasil é um país localizado na América do Sul. A língua oficial é o português.
    São Paulo é a maior cidade do Brasil. O Rio de Janeiro é conhecido por suas praias.
    A Amazônia é a maior floresta tropical do mundo. O futebol é muito popular no Brasil.
    A culinária brasileira é diversa e saborosa. O carnaval é uma festa tradicional.
    A música brasileira inclui samba, bossa nova e MPB. O clima é tropical na maior parte do país.
    """ * 10
    
    # Treinar o tokenizer
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=1,
        special_tokens=["<unk>", "<s>", "</s>", "<pad>"],
        show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    
    tokenizer.train_from_iterator([portuguese_text] * 100, trainer)
    
    # Converter para PreTrainedTokenizerFast
    tokenizer_fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        model_max_length=2048,
        padding_side="right",
        truncation_side="right",
        clean_up_tokenization_spaces=False
    )
    
    # Validar
    assert tokenizer_fast.pad_token == "<pad>"
    assert tokenizer_fast.eos_token == "</s>"
    assert tokenizer_fast.bos_token == "<s>"
    assert tokenizer_fast.unk_token == "<unk>"
    
    logger.info("✅ Tokenizer português criado com sucesso")
    return tokenizer_fast


def create_usbabc_model(
    model_size: str = "small",
    vocab_size: int = 32000,
    custom_config: Optional[Dict[str, Any]] = None,
    save_path: Optional[str] = None
) -> Tuple[USBABCForCausalLM, PreTrainedTokenizerFast]:
    """
    Cria um modelo USBABC do zero
    
    Args:
        model_size: Tamanho do modelo ('small', 'medium', 'large', 'custom')
        vocab_size: Tamanho do vocabulário
        custom_config: Configurações personalizadas
        save_path: Caminho para salvar o modelo
        
    Returns:
        Tuple[USBABCForCausalLM, PreTrainedTokenizerFast]: Modelo e tokenizer
    """
    logger.info(f"🚀 Criando modelo USBABC {model_size}")
    
    # Configurações predefinidas
    size_configs = {
        "small": {
            "hidden_size": 512,
            "intermediate_size": 1376,
            "num_hidden_layers": 8,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
            "max_position_embeddings": 2048
        },
        "medium": {
            "hidden_size": 768,
            "intermediate_size": 2048,
            "num_hidden_layers": 12,
            "num_attention_heads": 12,
            "num_key_value_heads": 12,
            "max_position_embeddings": 2048
        },
        "large": {
            "hidden_size": 1024,
            "intermediate_size": 2816,
            "num_hidden_layers": 16,
            "num_attention_heads": 16,
            "num_key_value_heads": 16,
            "max_position_embeddings": 4096
        }
    }
    
    # Configuração base
    if model_size in size_configs:
        config_dict = size_configs[model_size].copy()
    else:
        config_dict = size_configs["small"].copy()
    
    # Aplicar configurações personalizadas
    if custom_config:
        config_dict.update(custom_config)
    
    # Adicionar vocab_size
    config_dict["vocab_size"] = vocab_size
    
    # Criar configuração
    config = USBABCConfig(**config_dict)
    
    logger.info(f"📋 Configuração do modelo:")
    logger.info(f"   - Vocab size: {config.vocab_size}")
    logger.info(f"   - Hidden size: {config.hidden_size}")
    logger.info(f"   - Layers: {config.num_hidden_layers}")
    logger.info(f"   - Attention heads: {config.num_attention_heads}")
    logger.info(f"   - Max position: {config.max_position_embeddings}")
    
    # Criar tokenizer
    tokenizer = create_portuguese_tokenizer(vocab_size)
    
    # Criar modelo
    logger.info("🔧 Inicializando modelo...")
    model = USBABCForCausalLM(config)
    
    # Inicializar pesos
    model.apply(model._init_weights)
    
    # Configurar tokenizer no modelo
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.bos_token_id = tokenizer.bos_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    
    # Salvar se especificado
    if save_path:
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"💾 Salvando modelo em {save_path}")
        
        # Salvar modelo
        model.save_pretrained(save_path)
        tokenizer.save_pretrained(save_path)
        
        # Salvar informações adicionais
        model_info = {
            "model_type": "usbabc",
            "model_size": model_size,
            "vocab_size": vocab_size,
            "created_at": str(datetime.datetime.now()),
            "parameters": sum(p.numel() for p in model.parameters()),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "config": config_dict
        }
        
        with open(save_path / "model_info.json", "w", encoding="utf-8") as f:
            json.dump(model_info, f, indent=2, ensure_ascii=False)
        
        logger.info(f"✅ Modelo salvo com {model_info['parameters']:,} parâmetros")
        
        # Converter para GGUF PRIMEIRO, depois criar ZIP com GGUF
        try:
            logger.info("🔄 Convertendo modelo para GGUF...")
            gguf_path = convert_to_gguf(str(save_path))
            
            if gguf_path and os.path.exists(gguf_path):
                logger.info("🔄 Criando ZIP do modelo com GGUF...")
                zip_path = create_model_zip_with_gguf(str(save_path), gguf_path)
                logger.info(f"📦 ZIP do modelo GGUF criado: {zip_path}")
            else:
                logger.warning("⚠️ Conversão GGUF falhou, criando ZIP com SafeTensors...")
                zip_path = create_model_zip(str(save_path))
                logger.info(f"📦 ZIP do modelo SafeTensors criado: {zip_path}")
                
        except Exception as e:
            logger.error(f"❌ Erro ao criar modelo GGUF: {e}")
            import traceback
            logger.error(traceback.format_exc())
            # Fallback para SafeTensors
            try:
                logger.info("🔄 Fallback: Criando ZIP com SafeTensors...")
                zip_path = create_model_zip(str(save_path))
                logger.info(f"📦 ZIP do modelo SafeTensors criado: {zip_path}")
            except Exception as e2:
                logger.error(f"❌ Erro no fallback: {e2}")
    
    logger.info("✅ Modelo USBABC criado com sucesso")
    return model, tokenizer


def create_small_portuguese_model(save_path: str = "modelos/usbabc-small-pt") -> Tuple[USBABCForCausalLM, PreTrainedTokenizerFast]:
    """
    Cria um modelo pequeno otimizado para português brasileiro
    
    Args:
        save_path: Caminho para salvar o modelo
        
    Returns:
        Tuple[USBABCForCausalLM, PreTrainedTokenizerFast]: Modelo e tokenizer
    """

    logger.info("🇧🇷 Criando modelo pequeno para português brasileiro")
    
    # Configuração otimizada para português
    portuguese_config = {
        "hidden_size": 512,
        "intermediate_size": 1376,
        "num_hidden_layers": 8,
        "num_attention_heads": 8,
        "num_key_value_heads": 8,
        "max_position_embeddings": 2048,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "attention_dropout": 0.0,
        "hidden_act": "silu"
    }
    
    return create_usbabc_model(
        model_size="custom",
        vocab_size=32000,
        custom_config=portuguese_config,
        save_path=save_path
    )


def load_usbabc_model(model_path: str) -> Tuple[USBABCForCausalLM, PreTrainedTokenizerFast]:
    """
    Carrega um modelo USBABC salvo
    
    Args:
        model_path: Caminho do modelo
        
    Returns:
        Tuple[USBABCForCausalLM, PreTrainedTokenizerFast]: Modelo e tokenizer
    """
    logger.info(f"📂 Carregando modelo USBABC de {model_path}")
    
    model_path = Path(model_path)
    
    if not model_path.exists():
        raise FileNotFoundError(f"Modelo não encontrado: {model_path}")
    
    # Carregar configuração
    config = USBABCConfig.from_pretrained(model_path)
    
    # Carregar modelo
    model = USBABCForCausalLM.from_pretrained(model_path, config=config)
    
    # Carregar tokenizer
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model_path)
    
    logger.info("✅ Modelo USBABC carregado com sucesso")
    return model, tokenizer


def get_model_info(model_path: str) -> Dict[str, Any]:
    """
    Obtém informações sobre um modelo USBABC
    
    Args:
        model_path: Caminho do modelo
        
    Returns:
        Dict[str, Any]: Informações do modelo
    """
    model_path = Path(model_path)
    info_file = model_path / "model_info.json"
    
    if info_file.exists():
        with open(info_file, "r", encoding="utf-8") as f:
            return json.load(f)
    
    # Fallback: carregar configuração básica
    try:
        config = USBABCConfig.from_pretrained(model_path)
        return {
            "model_type": "usbabc",
            "vocab_size": config.vocab_size,
            "hidden_size": config.hidden_size,
            "num_hidden_layers": config.num_hidden_layers,
            "num_attention_heads": config.num_attention_heads,
            "max_position_embeddings": config.max_position_embeddings
        }
    except Exception as e:
        logger.error(f"Erro ao obter informações do modelo: {e}")
        return {}


if __name__ == "__main__":
    # Teste de criação de modelo
    logging.basicConfig(level=logging.INFO)
    
    print("🧪 Testando criação de modelo USBABC...")
    
    # Criar modelo pequeno
    model, tokenizer = create_small_portuguese_model("test_model")
    
    # Testar tokenização
    text = "Olá, como você está hoje?"
    tokens = tokenizer.encode(text)
    decoded = tokenizer.decode(tokens)
    
    print(f"Texto original: {text}")
    print(f"Tokens: {tokens}")
    print(f"Decodificado: {decoded}")
    
    # Testar geração
    input_ids = torch.tensor([tokens])
    with torch.no_grad():
        outputs = model(input_ids)
        logits = outputs.logits
        
    print(f"Shape dos logits: {logits.shape}")
    print("✅ Teste concluído com sucesso!")