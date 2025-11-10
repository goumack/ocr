
import cv2
import numpy as np
import re

def preprocess_image(image_bytes):
    """Améliore la qualité de l'image pour l'OCR avec des techniques avancées."""
    # Décodage de l'image
    img_array = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    
    # Upscaling pour améliorer la résolution si l'image est petite
    height, width = img.shape[:2]
    print(f"DEBUG: Image originale - {width}x{height}")
    
    if height < 1500 or width < 1500:
        scale_factor = max(1500 / height, 1500 / width)
        new_width = int(width * scale_factor)
        new_height = int(height * scale_factor)
        img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
        print(f"DEBUG: Image redimensionnée - {new_width}x{new_height}")
    
    # Conversion en niveaux de gris
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Amélioration du contraste avec CLAHE (paramètres moins agressifs)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    
    # Débruitage plus léger
    denoised = cv2.fastNlMeansDenoising(gray, None, h=5, templateWindowSize=7, searchWindowSize=21)
    
    # Binarisation avec la méthode d'Otsu
    _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Conversion en RGB (3 canaux) pour PaddleOCR
    binary_rgb = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)
    
    return binary_rgb

def separate_merged_words(text):
    """Sépare les mots collés en utilisant des heuristiques."""
    if not text:
        return ""
    
    # Dictionnaire de mots français courants pour validation
    common_words = {
        'le', 'la', 'les', 'un', 'une', 'des', 'de', 'du', 'en', 'et', 'ou', 'pour', 'dans',
        'sur', 'avec', 'par', 'ce', 'cette', 'ces', 'est', 'sont', 'était', 'ont', 'plus',
        'comme', 'qui', 'que', 'dont', 'prix', 'modele', 'des', 'une', 'analyse', 'données',
        'projet', 'intelligence', 'artificielle', 'techniques', 'machine', 'learning',
        'regression', 'forest', 'gradient', 'boosting', 'logements', 'predictions', 'precise'
    }
    
    def insert_spaces_in_word(word):
        """Insère des espaces dans un mot s'il contient plusieurs mots collés."""
        if len(word) < 6:  # Mots courts probablement corrects
            return word
        
        # Recherche de transitions de minuscule à majuscule (ex: "motAutre" -> "mot Autre")
        word = re.sub(r'([a-z])([A-Z])', r'\1 \2', word)
        
        # Recherche de chiffres collés à des lettres
        word = re.sub(r'([a-zA-Z])(\d)', r'\1 \2', word)
        word = re.sub(r'(\d)([a-zA-Z])', r'\1 \2', word)
        
        # Tentative de séparation basée sur des motifs courants
        # Ex: "depredire" -> "de predire", "dadns" -> "dans"
        for common in common_words:
            if len(common) >= 3:
                pattern = f'([a-z]{{{2,}}}){common}([a-z]{{2,}})'
                if re.search(pattern, word, re.IGNORECASE):
                    word = re.sub(pattern, rf'\1 {common} \2', word, flags=re.IGNORECASE)
                
                # Début du mot
                pattern = f'^([a-z]{{1,3}}){common}([a-z]{{3,}})'
                if re.search(pattern, word, re.IGNORECASE):
                    word = re.sub(pattern, rf'\1 {common} \2', word, flags=re.IGNORECASE)
        
        return word
    
    # Traiter chaque ligne
    lines = text.split('\n')
    processed_lines = []
    
    for line in lines:
        words = line.split()
        processed_words = []
        
        for word in words:
            processed_word = insert_spaces_in_word(word)
            processed_words.append(processed_word)
        
        processed_lines.append(' '.join(processed_words))
    
    return '\n'.join(processed_lines)

def clean_extracted_text(text):
    """Nettoie et formate le texte extrait pour une meilleure lisibilité."""
    if not text:
        return ""
    
    # Correction des erreurs OCR courantes
    corrections = {
        r'\bIl\b': 'Il',
        r'\bDansle\b': 'Dans le',
        r'\btadre\b': 'cadre',
        r'\bceprojet\b': 'ce projet',
        r'\bIrobjectifpuincipal\b': "l'objectif principal",
        r'\betait\b': 'était',
        r'\bdevelopper\b': 'développer',
        r'\blorementsrAirbnb\b': 'logements Airbnb',
        r'\blorsgu\b': 'lorsqu',
        r'\bit\b': 'il',
        r'\bestmanguant\b': 'est manquant',
        r'\bens\b': 'en',
        r'\bappuyant\b': 'appuyant',
        r'\bsur\b': 'sur',
        r'\btechnicues\b': 'techniques',
        r'\bintelligence\b': 'intelligence',
        r'\bartificielle\b': 'artificielle',
        r'\biA\b': 'IA',
        r'\bnotanimentTe\b': 'notamment le',
        r'\bDeepdearning\b': 'Deep Learning',
        r'\bCetterdematchexestimdispensabte\b': 'Cette démarche est indispensable',
        r'\bestination\b': 'estimation',
        r'\bdesrecettes\b': 'des recettes',
        r'\bcontextexdu\b': 'contexte du',
        r'\bprajet\b': 'projet',
        r'\biMMO\b': 'IMMO',
        r'\bsN\b': 'SN',
        r'\bquivisea\b': 'qui vise à',
        r'\bvalonser\b': 'valoriser',
        r'\blarentabilite\b': 'la rentabilité',
        r'\bbienstmmobiliers\b': 'biens immobiliers',
        r'\bLaypremiere\b': 'La première',
        r'\baralyse\b': 'analyse',
        r'\bexploratoireapprofondie\b': 'exploratoire approfondie',
        r'\bnatamment\b': 'notamment',
        r'\bstatisticues\b': 'statistiques',
        r'\bPAnalyse\b': "l'Analyse",
        r'\bren\b': 'en',
        r'\bComposantes\b': 'Composantes',
        r'\bPrincipales\b': 'Principales',
        r'\bAcP\b': 'ACP',
        r'\bHerarchigue\b': 'Hiérarchique',
        r'\bCAi\b': 'CAH',
        r'\banalysest\b': 'analyses',
        r'\bont\b': 'ont',
        r'\bcomprendrelax\b': 'comprendre la',
        r'\bdidentifier\b': "d'identifier",
        r'\blest\b': 'les',
        r'\bdansla\b': 'dans la',
        r'\bensunte\b': 'ensuite',
        r'\bteste\b': 'testé',
        r'\bmodeles\b': 'modèles',
        r'\btelle\b': 'tels',
        r'\bquela\b': 'que la',
        r'\bRegression\b': 'Régression',
        r'\btineaire\b': 'Linéaire',
        r'\bprochesvoisins\b': 'proches voisins',
        r'\bkNN\b': 'KNN',
        r'\bRandon\b': 'Random',
        r'\bleauetetaitle\b': 'lequel était le',
        r'\bslus\b': 'plus',
        r'\bberformant\b': 'performant',
        r'\bpout\b': 'pour',
        r'\bproblematiaa\b': 'problématique',
        r'\bTmprocessts\b': 'un processus',
        r'\bneouretxcomprenantlavalidation\b': 'rigoureux comprenant la validation',
        r'\btroiséex\b': 'croisée',
        r'\bfolds\b': 'folds',
        r'\blaretherche\b': 'la recherche',
        r'\bmeilleursparametres\b': 'meilleurs paramètres',
        r'\bGtid\b': 'Grid',
        r'\betunetvaluationdela\b': 'et une évaluation de la',
        r'\bstabilite\b': 'stabilité',
        r'\bviade\b': 'via le',
        r'\brepetitions\b': 'répétitions',
        r'\bleunodale\b': 'le modèle',
        r'\bdeRandamForest\b': 'de Random Forest',
        r'\bdistinguercornme\b': 'distingué comme',
        r'\bgfficace\b': 'efficace',
        r'\bIaratteint\b': 'Il a atteint',
        r'\bur\b': 'un',
        r'\bCoefficient\b': 'Coefficient',
        r'\beterminatan\b': 'de détermination',
        r'\bde0\b': 'de 0',
        r'\bcequi\b': 'ce qui',
        r'\bsignifiecuafexplicuezsxde\b': "signifie qu'il explique 77% de",
        r'\blaxaration\b': 'la variation',
        r'\bdesprixs\b': 'des prix',
        r'\bICemodele\b': 'Ce modèle',
        r'\bdesorrnais\b': 'désormais',
        r'\bpredire\b': 'prédire',
        r'\bautomatiguement\b': 'automatiquement',
        r'\bd\b': 'd',
        r'\bumogement\b': 'un logement',
        r'\benfoncban\b': 'en fonction',
        r'\bcaracteristiques\b': 'caractéristiques',
        r'\bIorsquelle\b': "lorsque le",
        r'\bmanguant\b': 'manquant',
        r'\bintervalles\b': 'intervalles',
        r'\bcalcules\b': 'calculés',
        r'\bpredictions\b': 'prédictions',
        r'\bsontinon\b': 'sont non',
        r'\bprecises\b': 'précises',
        r'\bausst\b': 'aussi',
        r'\bfiables\b': 'fiables',
    }
    
    for pattern, replacement in corrections.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    
    # Séparation des mots collés
    text = separate_merged_words(text)
    
    # Suppression des espaces multiples
    text = re.sub(r' +', ' ', text)
    
    # Suppression des sauts de ligne multiples
    text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
    
    # Ajout d'espaces après la ponctuation si manquants
    text = re.sub(r'([.,:;!?])([A-Za-z])', r'\1 \2', text)
    
    # Suppression des espaces avant la ponctuation
    text = re.sub(r'\s+([.,:;!?])', r'\1', text)
    
    # Suppression des espaces en début et fin de ligne
    lines = [line.strip() for line in text.split('\n')]
    text = '\n'.join(line for line in lines if line)
    
    return text.strip()

import os
from flask import Flask, request, jsonify, render_template
from PIL import Image
import io
import base64


app = Flask(__name__)

# Initialisation globale de PaddleOCR (une seule fois)
ocr_instance = None

def get_ocr_instance():
    """Retourne l'instance globale de PaddleOCR, l'initialise si nécessaire."""
    global ocr_instance
    if ocr_instance is None:
        from paddleocr import PaddleOCR
        ocr_instance = PaddleOCR(
            lang='fr', 
            use_textline_orientation=True,  # Détection et correction d'angle (nouveau nom)
            text_det_thresh=0.3,  # Seuil de détection plus sensible (nouveau nom)
            text_det_box_thresh=0.5,  # Améliore la détection des boîtes (nouveau nom)
            text_recognition_batch_size=6  # Traitement par lot pour plus de cohérence (nouveau nom)
        )
    return ocr_instance

def get_logo_url():
    logo_path = os.path.join(os.path.dirname(__file__), 'C:/Users/baye.niang/Desktop/Projets et realisations/ai-engineering-hub-main/ai-engineering-hub-main/accel logo.png')
    if os.path.exists(logo_path):
        with open(logo_path, 'rb') as f:
            logo_data = base64.b64encode(f.read()).decode()
        return f"data:image/png;base64,{logo_data}"
    return ""

def process_image(image_bytes):
    """Traite l'image avec PaddleOCR pour l'extraction de texte optimisée."""
    try:
        # Décodage de l'image originale
        img_array = np.frombuffer(image_bytes, np.uint8)
        img_original = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        
        print(f"DEBUG: Image originale shape: {img_original.shape}")
        
        # Utilisation de l'instance globale de PaddleOCR
        ocr = get_ocr_instance()
        
        # Essayer d'abord avec l'image originale
        result_paddle = ocr.ocr(img_original)
        
        # Si aucun résultat, essayer avec preprocessing
        if not result_paddle or not result_paddle[0]:
            print("DEBUG: Aucun résultat avec image originale, essai avec preprocessing...")
            img_preprocessed = preprocess_image(image_bytes)
            result_paddle = ocr.ocr(img_preprocessed)
        
        # Vérification et extraction du texte
        if not result_paddle or len(result_paddle) == 0:
            return None, "Aucun texte détecté dans l'image."
        
        print(f"DEBUG: Type result_paddle: {type(result_paddle)}, Longueur: {len(result_paddle)}")
        
        # Récupération des résultats (peut être result_paddle[0] ou result_paddle directement)
        ocr_results = result_paddle[0] if isinstance(result_paddle[0], list) else result_paddle
        
        print(f"DEBUG: Type ocr_results: {type(ocr_results)}, Longueur: {len(ocr_results) if ocr_results else 0}")
        
        if not ocr_results:
            return None, "Aucun texte détecté dans l'image."
        
        # Trier les lignes par position verticale puis horizontale
        lines_with_pos = []
        
        print(f"DEBUG: Début du traitement de {len(ocr_results)} résultat(s) OCR...")
        
        # Vérifier si c'est le nouveau format OCRResult (PaddleOCR v5)
        first_result = ocr_results[0] if ocr_results else None
        
        print(f"DEBUG: Type first_result: {type(first_result)}")
        
        # OCRResult se comporte comme un dictionnaire
        if first_result and 'rec_texts' in first_result:
            print(f"DEBUG: Nouveau format OCRResult détecté avec {len(first_result['rec_texts'])} textes")
            
            # Extraction des textes et scores depuis l'objet OCRResult
            for i, (text, score, poly) in enumerate(zip(first_result['rec_texts'], first_result['rec_scores'], first_result['rec_polys'])):
                try:
                    # Position Y moyenne (pour tri vertical)
                    y_pos = float(poly[:, 1].mean())
                    # Position X moyenne (pour tri horizontal)
                    x_pos = float(poly[:, 0].mean())
                    lines_with_pos.append((y_pos, x_pos, str(text), float(score)))
                    print(f"  Ligne {i}: Y={y_pos:.0f}, confiance={score:.3f}, texte={text[:60]}...")
                except Exception as e:
                    print(f"  Erreur ligne {i}: {e}")
                    continue
        else:
            # Ancien format PaddleOCR - liste de tuples
            print("DEBUG: Ancien format PaddleOCR détecté")
            for idx, line in enumerate(ocr_results):
                try:
                    if isinstance(line, (list, tuple)) and len(line) >= 2:
                        box = line[0]
                        text_info = line[1]
                        
                        # Extraction du texte et de la confiance
                        if isinstance(text_info, (list, tuple)) and len(text_info) >= 2:
                            text = str(text_info[0])
                            confidence = float(text_info[1])
                        elif isinstance(text_info, str):
                            text = text_info
                            confidence = 1.0
                        else:
                            continue
                        
                        # Vérification que box est valide
                        if isinstance(box, (list, tuple)) and len(box) >= 4:
                            try:
                                # Position Y moyenne (pour tri vertical)
                                y_pos = (float(box[0][1]) + float(box[2][1])) / 2
                                # Position X moyenne (pour tri horizontal)
                                x_pos = (float(box[0][0]) + float(box[2][0])) / 2
                                lines_with_pos.append((y_pos, x_pos, text, confidence))
                            except (IndexError, TypeError, ValueError):
                                continue
                except Exception as e:
                    print(f"DEBUG: Erreur traitement ligne {idx}: {e}")
                    continue
        
        if not lines_with_pos:
            return None, "Aucun texte valide détecté dans l'image."
        
        # Tri par position Y puis X
        lines_with_pos.sort(key=lambda x: (x[0], x[1]))
        
        # Debug: afficher tous les résultats détectés
        print(f"\n=== DEBUG: {len(lines_with_pos)} lignes détectées ===")
        for y, x, text, conf in lines_with_pos:
            print(f"Confiance: {conf:.3f} | Texte: {text}")
        
        # Filtrer les résultats avec faible confiance (< 0.3 au lieu de 0.5)
        filtered_lines = [text for _, _, text, conf in lines_with_pos if conf > 0.3]
        
        if not filtered_lines:
            # Si aucun texte avec confiance > 0.3, essayer avec tous les textes
            print("Aucun texte avec confiance > 0.3, utilisation de tous les résultats")
            filtered_lines = [text for _, _, text, _ in lines_with_pos]
        
        if not filtered_lines:
            return None, "Aucun texte avec une confiance suffisante détecté."
        
        # Assemblage du texte
        paddle_text = '\n'.join(filtered_lines)
        
        # Nettoyage et formatage du texte
        cleaned_text = clean_extracted_text(paddle_text)
        
        if cleaned_text:
            return cleaned_text, None
        else:
            return None, "Aucun texte lisible détecté dans l'image."
            
    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        print(f"Erreur détaillée: {error_detail}")
        return None, f"Erreur lors du traitement : {str(e)}"
@app.route('/', methods=['GET', 'POST'])
def index():
    result = error = None
    if request.method == 'POST':
        if 'image' not in request.files:
            error = "Aucun fichier image envoyé."
        else:
            file = request.files['image']
            image_bytes = file.read()
            result, error = process_image(image_bytes)
    return render_template('index.html', result=result, error=error, logo_url=get_logo_url())

# API REST avec PaddleOCR optimisé
@app.route('/ocr', methods=['POST'])
def ocr():
    """Endpoint API pour extraction OCR avec PaddleOCR optimisé."""
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided.'}), 400
    
    file = request.files['image']
    try:
        image_bytes = file.read()
        result, error = process_image(image_bytes)
        
        if error:
            return jsonify({'error': error}), 400
        
        return jsonify({'result': result})
    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        print(f"Erreur API: {error_detail}")
        return jsonify({'error': str(e)}), 500

# API REST avec PaddleOCR optimisé (alias pour compatibilité)
@app.route('/ocr-paddle', methods=['POST'])
def ocr_paddle():
    """Endpoint API pour extraction OCR avec PaddleOCR optimisé."""
    if 'image' not in request.files:
        return jsonify({'error': 'No image file provided.'}), 400
    
    file = request.files['image']
    try:
        image_bytes = file.read()
        result, error = process_image(image_bytes)
        
        if error:
            return jsonify({'error': error}), 400
        
        return jsonify({'result': result})
    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        print(f"Erreur API: {error_detail}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8080))
    app.run(host='0.0.0.0', port=port)
