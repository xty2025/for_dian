from  gensim.models import KeyedVectors
import gensim.downloader as api
import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# 直接从huggingface下载模型文件后加载
model = KeyedVectors.load_word2vec_format('GoogleNews-vectors-negative300.bin.gz', binary=True)
linux_sim=model.most_similar('linux',topn=10)
linux_vec=[model.get_vector(word)for word,_ in linux_sim]
linux_vec.insert(0,model.get_vector('linux'))


beach_sim=model.most_similar('beach',topn=10)
beach_vec=[model.get_vector(word)for word,_ in linux_sim]
beach_vec.insert(0,model.get_vector('beach'))


all_vectors=np.vstack([linux_vec,beach_vec])
pca=PCA(n_component=2)
vector_2d=pca.fit_transform(all_vectors)


linux_2d=vector_2d[:len(linux_vec)]
beach_2d=vector_2d[len(linux_vec):]


plt.figure(figsize=(12, 8))

# 绘制linux相关词及其向量指向
plt.scatter(linux_2d[:, 0], linux_2d[:, 1], c='blue', label='Linux Related Words')
for i, (word, _) in enumerate(linux_sim):
    plt.annotate(word, (linux_2d[i+1, 0], linux_2d[i+1, 1]))
    plt.arrow(0, 0, linux_2d[i+1, 0], linux_2d[i+1, 1], 
              head_width=0.1, head_length=0.2, fc='blue', ec='blue', alpha=0.3)
plt.annotate('linux', (linux_2d[0, 0], linux_2d[0, 1]))
plt.arrow(0, 0, linux_2d[0, 0], linux_2d[0, 1], 
          head_width=0.1, head_length=0.2, fc='blue', ec='blue', alpha=0.3)

# 绘制beach相关词及其向量指向
plt.scatter(beach_2d[:, 0], beach_2d[:, 1], c='red', label='Beach Related Words')
for i, (word, _) in enumerate(beach_sim):
    plt.annotate(word, (beach_2d[i+1, 0], beach_2d[i+1, 1]))
    plt.arrow(0, 0, beach_2d[i+1, 0], beach_2d[i+1, 1], 
              head_width=0.1, head_length=0.2, fc='red', ec='red', alpha=0.3)
plt.annotate('beach', (beach_2d[0, 0], beach_2d[0, 1]))
plt.arrow(0, 0, beach_2d[0, 0], beach_2d[0, 1], 
          head_width=0.1, head_length=0.2, fc='red', ec='red', alpha=0.3)

plt.title('2D Visualization of Linux and Beach Related Words (with Vector Directions)')
plt.legend()
plt.grid(True)
plt.axis('equal')  # Keep coordinate axes proportional
plt.show()


print("\nLinux:")
for word,score in linux_sim:
    print(f"{word}:{score:.4f}")

print("\nBeach:")
for word,score in beach_sim:
    print(f"{word}:{score:.4f}")


# 输出linux这个词的向量
print("\n'linux'的词向量:")
linux_vector = model.get_vector('linux')
print(linux_vector)
print(f"向量维度: {linux_vector.shape}")