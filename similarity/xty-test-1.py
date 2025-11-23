"""
from gensim.models import Word2Vec
# 加载模型（替换为你的模型路径）
model = Word2Vec.load(r"F:/点春季学习/文本相似度/my_word2vec.model")
# 比较两个词的相似度
word1 = "good"
word2 = "excellent"
try:
    similarity = model.wv.similarity(word1, word2)
    print(f"词语 '{word1}' 和 '{word2}' 的相似度为: {similarity:.4f}")
except KeyError as e:
    print(f"错误：{e} - 词不在模型词汇表中。")


"""
from gensim.models import Word2Vec

# 加载模型（请替换为你的模型路径）
model_path = r"F:\点春季学习\文本相似度\my_word2vec.model"
model = Word2Vec.load(model_path)

def find_similar_words(query_word, topn=5):
    try:
        # 查找相似词（topn指定返回数量）
        similar_words = model.wv.most_similar(positive=[query_word], topn=topn)
        return similar_words
    except KeyError:
        # 处理词不在模型中的情况
        return f"错误：词 '{query_word}' 不在模型的词汇表中！"
if __name__ == "__main__":
    user_word = "good"  
    result = find_similar_words(user_word)
    
    if isinstance(result, list):
        print(f"与 '{user_word}' 最相似的词（前{len(result)}个）：")
        for word, score in result:
            print(f"- {word}（相似度：{score:.4f}）")
    else:
        print(result)  
        
"""
1. 使用的程序中使用了pathlib库的Path、tqdm库、gensim库的utils模块中的simple_preprocess函数以及gensim库的Word2Vec模型。
2. 文件路径设定将path设定为Path(r'/Users/boyao/Desktop')，用于后续遍历该路径下的文件。
3. 待比较文本定义了两个待比较相似度的文本t1 = 'happy'和t2 = 'satisfied'。
4. 数据预处理：通过遍历指定路径下的所有.txt文件读取文件内容并使用simple_preprocess函数进行预处将处理后的句子添加到sentences列表中。
5. 模型训练使用Word2Vec对sentences进行训练生成模型model。
6. 计算相似度最后使用model.wv.similarity(t1, t2)计算并输出t1和t2的相似度。
"""        