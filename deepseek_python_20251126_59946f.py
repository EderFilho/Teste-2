# app.py
import os
import tempfile
import threading
from flask import Flask, render_template, request, jsonify, send_file
from flask_cors import CORS
import numpy as np
import librosa
import soundfile as sf
from werkzeug.utils import secure_filename
import zipfile
import io
import atexit
import shutil
import time

app = Flask(__name__)
CORS(app)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'dev-key-123')
app.config['UPLOAD_FOLDER'] = 'temp_uploads'
app.config['PROCESSED_FOLDER'] = 'temp_processed'
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB

# Criar pastas temporárias
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['PROCESSED_FOLDER'], exist_ok=True)

# Limpar arquivos temporários na saída
def cleanup():
    try:
        shutil.rmtree(app.config['UPLOAD_FOLDER'], ignore_errors=True)
        shutil.rmtree(app.config['PROCESSED_FOLDER'], ignore_errors=True)
    except:
        pass

atexit.register(cleanup)

class ProcessadorNuvem:
    def __init__(self):
        self.processos_ativos = {}
        self.cleanup_thread = threading.Thread(target=self.cleanup_old_files, daemon=True)
        self.cleanup_thread.start()
    
    def cleanup_old_files(self):
        """Limpa arquivos antigos periodicamente"""
        while True:
            time.sleep(3600)  # A cada 1 hora
            try:
                current_time = time.time()
                # Limpar uploads com mais de 1 hora
                for folder in [app.config['UPLOAD_FOLDER'], app.config['PROCESSED_FOLDER']]:
                    if os.path.exists(folder):
                        for file in os.listdir(folder):
                            file_path = os.path.join(folder, file)
                            if os.path.isfile(file_path):
                                if current_time - os.path.getctime(file_path) > 3600:  # 1 hora
                                    try:
                                        os.remove(file_path)
                                    except:
                                        pass
            except:
                pass
    
    def processar_lote(self, musicas_files, vinheta_file, volume, task_id):
        try:
            total_files = len(musicas_files)
            self.processos_ativos[task_id] = {
                'status': 'processando', 
                'progresso': 0,
                'total': total_files,
                'concluidos': 0,
                'arquivos_saida': []
            }
            
            # Salvar vinheta temporariamente
            vinheta_path = os.path.join(app.config['UPLOAD_FOLDER'], f"vinheta_{task_id}.wav")
            vinheta_file.save(vinheta_path)
            
            # Processar cada música
            for i, musica_file in enumerate(musicas_files):
                if self.processos_ativos[task_id].get('cancelado'):
                    break
                    
                try:
                    # Salvar música temporariamente
                    musica_path = os.path.join(app.config['UPLOAD_FOLDER'], f"musica_{task_id}_{i}.wav")
                    musica_file.save(musica_path)
                    
                    # Processar arquivo
                    arquivo_saida = self.processar_arquivo(musica_path, vinheta_path, volume, f"{task_id}_{i}")
                    
                    if arquivo_saida:
                        self.processos_ativos[task_id]['arquivos_saida'].append(arquivo_saida)
                    
                    # Atualizar progresso
                    self.processos_ativos[task_id]['concluidos'] = i + 1
                    self.processos_ativos[task_id]['progresso'] = int(((i + 1) / total_files) * 100)
                    
                    # Limpar arquivo temporário da música
                    try:
                        os.remove(musica_path)
                    except:
                        pass
                        
                except Exception as e:
                    print(f"Erro processando {musica_file.filename}: {e}")
                    continue
            
            # Limpar vinheta temporária
            try:
                os.remove(vinheta_path)
            except:
                pass
            
            if not self.processos_ativos[task_id].get('cancelado'):
                self.processos_ativos[task_id]['status'] = 'concluido'
            
            return True
            
        except Exception as e:
            self.processos_ativos[task_id] = {'status': 'erro', 'erro': str(e)}
            return False
    
    def processar_arquivo(self, musica_path, vinheta_path, volume, file_id):
        try:
            # Carregar áudios com sample rate reduzido para performance
            musica, sr_musica = librosa.load(musica_path, sr=22050)
            vinheta, sr_vinheta = librosa.load(vinheta_path, sr=22050)
            
            # Converter vinheta para mesma sample rate
            if sr_vinheta != sr_musica:
                vinheta = librosa.resample(vinheta, orig_sr=sr_vinheta, target_sr=sr_musica)
            
            duracao_vinheta_samples = len(vinheta)
            
            # Encontrar posições
            inicio_primeira = int(30 * sr_musica)
            fim_primeira = int(60 * sr_musica)
            fim_segunda = len(musica) - int(30 * sr_musica)
            inicio_segunda = len(musica) - int(60 * sr_musica)
            
            posicao1 = self.encontrar_melhor_posicao(musica, duracao_vinheta_samples, inicio_primeira, fim_primeira, sr_musica)
            posicao2 = self.encontrar_melhor_posicao(musica, duracao_vinheta_samples, inicio_segunda, fim_segunda, sr_musica)
            
            # Ajustar volume e inserir vinhetas
            volume_factor = volume / 100.0
            vinheta_ajustada = vinheta * volume_factor
            
            musica_com_vinhetas = musica.copy()
            
            # Primeira vinheta
            fim_vinheta1 = posicao1 + len(vinheta_ajustada)
            if fim_vinheta1 < len(musica_com_vinhetas):
                musica_com_vinhetas[posicao1:fim_vinheta1] += vinheta_ajustada
            
            # Segunda vinheta
            fim_vinheta2 = posicao2 + len(vinheta_ajustada)
            if fim_vinheta2 < len(musica_com_vinhetas):
                musica_com_vinhetas[posicao2:fim_vinheta2] += vinheta_ajustada
            
            # Salvar arquivo processado
            output_filename = f"processado_{file_id}.mp3"
            output_path = os.path.join(app.config['PROCESSED_FOLDER'], output_filename)
            sf.write(output_path, musica_com_vinhetas, sr_musica)
            
            return output_path
            
        except Exception as e:
            print(f"Erro no processamento individual: {e}")
            return None
    
    def encontrar_melhor_posicao(self, audio, duracao_vinheta, inicio, fim, sr):
        segmento = audio[inicio:fim]
        janela_size = 2048
        rms = []
        
        for i in range(0, len(segmento) - janela_size, janela_size):
            janela = segmento[i:i + janela_size]
            rms_val = np.sqrt(np.mean(janela**2))
            rms.append(rms_val)
        
        if not rms:
            return inicio
            
        rms = np.array(rms)
        pontos_calmas = np.argsort(rms)
        
        for ponto in pontos_calmas[:5]:
            posicao_absoluta = inicio + (ponto * janela_size)
            if posicao_absoluta + duracao_vinheta <= fim:
                return posicao_absoluta
                
        return inicio

# Instância global do processador
processador = ProcessadorNuvem()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/health')
def health_check():
    return jsonify({'status': 'healthy', 'message': 'AutoVinheta Cloud está funcionando!'})

@app.route('/processar', methods=['POST'])
def processar_musicas():
    try:
        if 'vinheta' not in request.files:
            return jsonify({'success': False, 'error': 'Vinheta não enviada'})
        
        vinheta = request.files['vinheta']
        musicas = request.files.getlist('musicas')
        volume = int(request.form.get('volume', 40))
        
        if vinheta.filename == '':
            return jsonify({'success': False, 'error': 'Nenhuma vinheta selecionada'})
        
        if len(musicas) == 0:
            return jsonify({'success': False, 'error': 'Nenhuma música selecionada'})
        
        # Gerar ID único para a tarefa
        task_id = f"task_{int(time.time())}_{len(processador.processos_ativos)}"
        
        # Processar em thread separada
        thread = threading.Thread(
            target=processador.processar_lote,
            args=(musicas, vinheta, volume, task_id)
        )
        thread.daemon = True
        thread.start()
        
        return jsonify({
            'success': True, 
            'task_id': task_id,
            'message': f'Processamento iniciado para {len(musicas)} música(s)'
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/status/<task_id>')
def verificar_status(task_id):
    try:
        if task_id not in processador.processos_ativos:
            return jsonify({'status': 'nao_encontrado', 'erro': 'Tarefa não encontrada'})
        
        info = processador.processos_ativos[task_id]
        
        if info['status'] == 'erro':
            return jsonify({'status': 'erro', 'erro': info.get('erro', 'Erro desconhecido')})
        elif info['status'] == 'concluido':
            return jsonify({
                'status': 'concluido',
                'progresso': 100,
                'concluidos': info['concluidos'],
                'total': info['total'],
                'arquivos_processados': len(info['arquivos_saida'])
            })
        else:
            return jsonify({
                'status': 'processando',
                'progresso': info['progresso'],
                'concluidos': info['concluidos'],
                'total': info['total']
            })
            
    except Exception as e:
        return jsonify({'status': 'erro', 'erro': str(e)})

@app.route('/cancelar/<task_id>', methods=['POST'])
def cancelar_processamento(task_id):
    try:
        if task_id in processador.processos_ativos:
            processador.processos_ativos[task_id]['cancelado'] = True
            processador.processos_ativos[task_id]['status'] = 'cancelado'
        
        return jsonify({'success': True, 'message': 'Processamento cancelado'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/download/<task_id>')
def download_arquivos(task_id):
    try:
        if task_id not in processador.processos_ativos:
            return "Tarefa não encontrada", 404
        
        info = processador.processos_ativos[task_id]
        arquivos_saida = info.get('arquivos_saida', [])
        
        if not arquivos_saida:
            return "Nenhum arquivo processado encontrado", 404
        
        # Criar arquivo ZIP
        zip_buffer = io.BytesIO()
        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
            for i, arquivo_path in enumerate(arquivos_saida):
                if os.path.exists(arquivo_path):
                    # Nome amigável para o arquivo
                    nome_original = f"musica_processada_{i+1}.mp3"
                    zip_file.write(arquivo_path, nome_original)
        
        zip_buffer.seek(0)
        
        # Limpar arquivos processados após o download
        for arquivo_path in arquivos_saida:
            try:
                os.remove(arquivo_path)
            except:
                pass
        
        return send_file(
            zip_buffer,
            as_attachment=True,
            download_name=f'musicas_processadas_{task_id}.zip',
            mimetype='application/zip'
        )
        
    except Exception as e:
        return f"Erro ao criar download: {str(e)}", 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)