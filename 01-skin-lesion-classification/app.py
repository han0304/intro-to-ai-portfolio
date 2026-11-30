import gradio as gr
from fastai.vision.all import *

# 1. 載入妳訓練好的最佳 fastai 模型
learn = load_learner('export.pkl')

# 2. 定義類別名稱對照表（讓網頁顯示得更專業，也可以寫中文）
labels = learn.dls.vocab
# 範例：['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']

def predict(img):
    # 轉成 fastai 能讀取的影像格式並預測
    img = PILImage.create(img)
    pred, pred_idx, probs = learn.predict(img)
    
    # 回傳一個字典，格式為 {類別名稱: 機率值}，Gradio 會自動畫成長條圖
    return {labels[i]: float(probs[i]) for i in range(len(labels))}

# 3. 建立 Gradio 使用者介面
interface = gr.Interface(
    fn=predict, 
    inputs=gr.Image(type="pil", label="請上傳皮膚病變照片"), 
    outputs=gr.Label(num_top_classes=3, label="預測前三高之機率疾病"),
    title="🔬 皮膚病變 AI 自動化輔助診斷系統",
    description="本系統響應 SDG 3 健康與福祉目標，基於 ResNet34 深度學習架構開發。請上傳 HAM10000 格式之皮膚病灶影像進行輔助分析。"
)

# 4. 啟動網頁
if __name__ == "__main__":
    interface.launch()