# 引入必要的库
#gensim-WordVec
#nltk-自然语言处理库，包括分词，标注等。
#os处理文件
#re正则表达式用于匹配处理数据
from gensim.models import Word2Vec
from tqdm import tqdm
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import os
nltk_data_dir = r"F:/点春季学习/nltk_data"
if not os.path.exists(nltk_data_dir):
    os.makedirs(nltk_data_dir)

nltk.data.path.append(nltk_data_dir)

def download_nltk_data(resource_path):
    """下载NLTK资源（需传入完整路径，如'tokenizers/punkt'）"""
    try:
        nltk.data.find(resource_path)  # 检查资源是否存在
        print(f"已安装: {resource_path}")
    except LookupError:
        # 提取包名（如从'tokenizers/punkt'中提取'punkt'）
        package_name = resource_path.split("/")[-1]
        print(f"下载 {package_name} 到 {nltk_data_dir}...")
        nltk.download(package_name, download_dir=nltk_data_dir)  # 下载到指定路径

# 调用时使用完整路径
download_nltk_data("tokenizers/punkt")    # 分词器
download_nltk_data("corpora/stopwords")   # 停用词

def read_data(file_path):
    try:
        df = pd.read_csv(file_path)
    except UnicodeDecodeError:
        df = pd.read_csv(file_path, encoding='latin-1')
    return df



def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    text=re.sub(r"[' ']+"," ",text)
    text=re.sub(r'\s+',' ',text).strip()
    #小写和去除非字母字符
    tokens = word_tokenize(text)
    #过滤停用词
    stop_words = set(stopwords.words('english'))
    tokens = [word for word in tokens if word not in stop_words]
    return tokens

def main():
    file_path = r"F:/点春季学习/文本相似度/imdb_tr (1).csv"
    
    print("right")
    df = read_data(file_path)
    
    if 'text' not in df.columns:
        print(f"error text:{df.columns}")
        return
    
    print("right...")
    sentences = []
    for text in tqdm(df['text'], desc='preprocessing'):
        if isinstance(text, str) and text.strip():
            tokens = preprocess_text(text)
            if tokens:
                sentences.append(tokens)
    
    if not sentences:
        print("error 1")
        return
    
    print(f"total {len(sentences)} sentences")
    
    print("preparing...")
    model = Word2Vec(
        sentences=sentences,
        vector_size=100,
        window=5,
        min_count=1,
        workers=4,
        epochs=5
    )#def train放在主函数里了
    
    model_path = r"F:/点春季学习/文本相似度/my_word2vec.model"
    model.save(model_path)
    print(f"success_to：{model_path}")
    
    if len(model.wv.index_to_key) > 0:
        test_word = model.wv.index_to_key[0]
        print(f"\n测试：与'{test_word}'最相似的词：")
        print(model.wv.most_similar(test_word, topn=5))

if __name__ == "__main__":
    main()
