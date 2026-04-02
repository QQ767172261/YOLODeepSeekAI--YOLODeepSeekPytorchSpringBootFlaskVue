**YOLO+DeepSeek+AI大模型苹果叶片病虫害检测系统**
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/bd80ab2ad95c4a488f57e18075d439bd.png)

YOLO+DeepSeek+Pytorch+SpringBoot+Flask+Vue技术栈
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f5a831d36d2c4d2bbe9cbaea073a9184.png)

提供：
1.整理好的yolo格式的数据集
2.详细的系统部署教程
3.实时视频，摄像头，图片检测
4.代码简洁，有注释
5.提供训练好的yolo权重

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/53c6e0d3d4704b43974a72e3c55aee54.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d07b9acd50f946c9b163fcccc35a2cc1.png)
*“基于YOLO+DeepSeek的苹果病虫害检测系统”**，该系统不仅实现了基础的视觉识别（黑星病、锈病、健康等），还结合了大语言模型（DeepSeek）生成专业的农业防治建议。

以下是构建该系统的**核心简易代码方案**，涵盖前后端及AI集成。

### 🏗️ 1. 系统架构概览

*   **前端**: Vue 3 + Element Plus (界面) + ECharts (数据大屏)
*   **后端业务**: Java SpringBoot (用户管理、记录存储、调用DeepSeek)
*   **后端算法**: Python Flask (YOLO模型推理)
*   **AI模型**: YOLOv8/v11 (视觉检测) + DeepSeek (文本建议)

---

### 💻 2. 核心代码实现

#### A. 算法服务层 (Python Flask + YOLO)

负责加载训练好的苹果病害模型，提供图片检测和实时视频流接口。

**`app.py`**
```python
from flask import Flask, request, jsonify, Response
from flask_cors import CORS
from ultralytics import YOLO
import cv2
import numpy as np
import base64
import time

app = Flask(__name__)
CORS(app)

# 加载训练好的苹果病害模型 
# 假设标签: 0:Apple_scab(黑星病), 1:Apple_rust(锈病), 2:Healthy(健康)
model = YOLO('weights/apple_disease_best.pt') 

@app.route('/api/detect/image', methods=['POST'])
def detect_image():
    if 'file' not in request.files:
        return jsonify({"error": "No file"}), 400
    
    file = request.files['file']
    img_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
    
    start = time.time()
    # YOLO推理
    results = model.predict(source=img, conf=0.5, verbose=False)
    end = time.time()
    
    detections = []
    annotated_img = img.copy()
    
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            xyxy = box.xyxy[0].cpu().numpy()
            label = model.names[cls_id]
            
            # 绘制框
            x1, y1, x2, y2 = map(int, xyxy)
            color = (0, 255, 0) if label == 'Healthy' else (0, 0, 255)
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated_img, f'{label} {conf:.2f}', (x1, y1-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            detections.append({
                "class": label,
                "confidence": round(conf, 4),
                "box": [int(x) for x in xyxy]
            })
    
    # 转Base64返回给前端
    _, buffer = cv2.imencode('.jpg', annotated_img)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    
    return jsonify({
        "code": 200,
        "data": {
            "image": f"data:image/jpeg;base64,{img_base64}",
            "detections": detections,
            "time_cost": round(end - start, 4)
        }
    })

@app.route('/api/video_stream')
def video_stream():
    """摄像头/视频流推流接口"""
    cap = cv2.VideoCapture(0) # 0为摄像头
    
    def generate():
        while True:
            success, frame = cap.read()
            if not success: break
            
            results = model.predict(source=frame, conf=0.5, verbose=False)
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cls = model.names[int(box.cls[0])]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, cls, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            ret, buffer = cv2.imencode('.jpg', frame)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
```

#### B. 业务后端 (Java SpringBoot)

负责接收前端请求，调用Python服务，并集成DeepSeek生成防治建议。

**`DetectionController.java`**
```java
@RestController
@RequestMapping("/api/detection")
@CrossOrigin(origins = "*")
public class DetectionController {

    @Autowired
    private DetectionService detectionService; // 调用Python服务
    
    @Autowired
    private DeepSeekService deepSeekService;   // 调用DeepSeek API

    @PostMapping("/upload")
    public Result<?> uploadAndDetect(@RequestParam("file") MultipartFile file) {
        try {
            // 1. 调用Python服务进行YOLO检测
            Map<String, Object> yoloResult = detectionService.callPythonAI(file);
            
            // 2. 提取检测结果 (例如: "检测到2个黑星病，1个健康")
            String summary = buildSummary((List<Map>) yoloResult.get("detections"));
            
            // 3. 调用DeepSeek生成农业建议
            String prompt = "苹果叶片检测结果显示：" + summary + "。请作为农业专家，针对检测到的病害（如黑星病），给出详细的病因分析、种植管理建议和治疗措施。";
            String aiAdvice = deepSeekService.chat(prompt);
            
            // 4. 组装返回
            yoloResult.put("ai_advice", aiAdvice);
            
            // 5. 保存记录到MySQL (省略)
            
            return Result.success(yoloResult);
        } catch (Exception e) {
            return Result.error("检测失败");
        }
    }
    
    // 辅助方法：简单统计
    private String buildSummary(List<Map> detections) {
        if (detections.isEmpty()) return "未检测到明显病害";
        // 这里可以写逻辑统计各类别数量，例如 "检测到3个黑星病"
        return "检测到病害样本"; 
    }
}
```

#### C. 前端实现 (Vue 3)

**`ImageDetect.vue` (检测与AI建议展示)**
```html
<template>
  <div class="detect-page">
    <!-- 上传区域 -->
    <el-upload action="#" :http-request="handleUpload" :show-file-list="false">
      <el-button type="primary" size="large">🍎 上传苹果叶片图片</el-button>
    </el-upload>

    <div v-if="resultImage" class="result-container">
      <!-- 左侧：检测结果图 -->
      <div class="image-box">
        <img :src="resultImage" class="detected-img" />
      </div>
      
      <!-- 右侧：AI分析报告 -->
      <div class="ai-panel">
        <h3>🤖 AI 农业专家建议 (DeepSeek)</h3>
        <div class="advice-text" v-html="formattedAdvice"></div>
        <el-button type="success" @click="exportPDF">📄 导出诊断报告</el-button>
      </div>
    </div>
  </div>
</template>

<script setup>
import { ref, computed } from 'vue';
import axios from 'axios';

const resultImage = ref('');
const aiAdvice = ref('');

const handleUpload = async (options) => {
  const formData = new FormData();
  formData.append('file', options.file);
  
  const res = await axios.post('http://localhost:8080/api/detection/upload', formData);
  if (res.data.code === 200) {
    resultImage.value = res.data.data.image; // 后端返回的Base64图
    aiAdvice.value = res.data.data.ai_advice; 
  }
};

// 将换行符转换为HTML <br> 以便显示格式
const formattedAdvice = computed(() => {
  if (!aiAdvice.value) return '';
  return aiAdvice.value.replace(/\n/g, '<br>');
});

const exportPDF = () => {
  alert("正在生成PDF诊断报告...");
  // 调用后端 /api/export/pdf 接口
};
</script>

<style scoped>
.result-container { display: flex; gap: 20px; margin-top: 20px; }
.image-box { flex: 1; text-align: center; }
.detected-img { max-width: 100%; border: 1px solid #ddd; border-radius: 8px; }
.ai-panel { flex: 1; background: #f0f9eb; padding: 20px; border-radius: 8px; border: 1px solid #e1f3d8; }
.advice-text { line-height: 1.8; color: #333; font-size: 14px; white-space: pre-wrap; }
</style>
```

**`Dashboard.vue` (首页可视化 - ECharts)**
```html
<template>
  <div class="dashboard">
    <el-row :gutter="20">
      <!-- 不同种类检测个数 (柱状图) -->
      <el-col :span="12">
        <el-card>
          <h3>不同病害检测统计</h3>
          <div ref="chartBar" style="height: 300px;"></div>
        </el-card>
      </el-col>
      <!-- 不同用户预测个数 (饼图) -->
      <el-col :span="12">
        <el-card>
          <h3>用户检测分布</h3>
          <div ref="chartPie" style="height: 300px;"></div>
        </el-card>
      </el-col>
    </el-row>
  </div>
</template>

<script setup>
import { onMounted, ref } from 'vue';
import * as echarts from 'echarts';

const chartBar = ref(null);
const chartPie = ref(null);

onMounted(() => {
  // 初始化柱状图
  const barChart = echarts.init(chartBar.value);
  barChart.setOption({
    xAxis: { type: 'category', data: ['黑星病', '锈病', '健康'] },
    yAxis: { type: 'value' },
    series: [{ 
      data: [120, 80, 300], 
      type: 'bar', 
      itemStyle: { color: '#67C23A' } 
    }]
  });

  // 初始化饼图
  const pieChart = echarts.init(chartPie.value);
  pieChart.setOption({
    series: [{
      type: 'pie',
      radius: '50%',
      data: [
        { value: 1024, name: 'admin' },
        { value: 300, name: 'user1' }
      ]
    }]
  });
});
</script>
```

---

### 🚀 3. 如何运行与定制

1.  **准备模型**:
    *   收集苹果叶片数据集（包含黑星病、锈病、健康）。
    *   使用 `yolo train model=yolov8n.pt data=apple.yaml epochs=100` 训练。
    *   将生成的 `best.pt` 放入 Python 项目的 `weights/` 目录。

2.  **启动服务**:
    *   **Python**: `python app.py` (端口 5000)
    *   **Java**: 运行 SpringBoot 主类 (端口 8080)
    *   **Vue**: `npm run dev` (端口 5173)

3.  **定制其他作物**:
    *   只需更换 **数据集** 和 **模型权重文件**。
    *   修改代码中的 `class_names` 映射（例如将 `Apple_scab` 改为 `Rice_blast` 稻瘟病）。
    *   系统架构无需改动，即可支持水稻、玉米、小麦等各种作物病虫害检测。


