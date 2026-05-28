import matplotlib.pyplot as plt
import numpy as np

drop_ratios = ['0%', '25%', '50%', '75%']
times_image = [0.59, 0.57, 0.59, 0.57]
times_video = [1.27, 1.09, 1.07, 1.06]
speedups_image = [1.00, 1.05, 1.01, 1.05]
speedups_video = [1.00, 1.16, 1.19, 1.20]

x = np.arange(len(drop_ratios))
width = 0.35

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('V2Drop on RTX 4060 (8GB, 4-bit Quantization)\nSynthetic Image QA vs Real Video Frame QA', 
             fontsize=13, fontweight='bold')

# 左上：推理时间对比
ax1 = axes[0, 0]
bars1 = ax1.bar(x - width/2, times_image, width, label='Synthetic Image QA', color='#2196F3', alpha=0.85)
bars2 = ax1.bar(x + width/2, times_video, width, label='Video Frame QA', color='#FF9800', alpha=0.85)
ax1.set_title('Inference Time per Question')
ax1.set_xlabel('Token Drop Ratio')
ax1.set_ylabel('Avg Time (s)')
ax1.set_xticks(x)
ax1.set_xticklabels(drop_ratios)
ax1.legend()
ax1.set_ylim(0, 1.6)
for bar in bars1:
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
             f'{bar.get_height():.2f}s', ha='center', fontsize=9)
for bar in bars2:
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
             f'{bar.get_height():.2f}s', ha='center', fontsize=9)

# 右上：加速比对比
ax2 = axes[0, 1]
ax2.plot(drop_ratios, speedups_image, 'o-', color='#2196F3', linewidth=2, markersize=8, label='Synthetic Image QA')
ax2.plot(drop_ratios, speedups_video, 's-', color='#FF9800', linewidth=2, markersize=8, label='Video Frame QA')
ax2.axhline(y=1.30, color='red', linestyle='--', linewidth=1.5, label='Paper result (1.30x)')
ax2.axhline(y=1.0, color='gray', linestyle='--', linewidth=1, label='Baseline')
ax2.set_title('Speedup vs Drop Ratio')
ax2.set_xlabel('Token Drop Ratio')
ax2.set_ylabel('Speedup')
ax2.set_ylim(0.85, 1.45)
ax2.legend(fontsize=9)
for i, s in enumerate(speedups_image):
    ax2.annotate(f'{s:.2f}x', (drop_ratios[i], s), textcoords='offset points',
                 xytext=(-18, 8), fontsize=9, color='#2196F3')
for i, s in enumerate(speedups_video):
    ax2.annotate(f'{s:.2f}x', (drop_ratios[i], s), textcoords='offset points',
                 xytext=(5, -15), fontsize=9, color='#FF9800')

# 左下：图片QA说明
ax3 = axes[1, 0]
ax3.axis('off')
image_info = [
    'Synthetic Image QA',
    '',
    'Input : 20 synthetic images (different color patterns)',
    'Questions: ActivityNet-QA val set (English)',
    'Answers : Short single-word answers',
    '',
    'Key findings:',
    '  - Speedup ~1.05x, plateaus after 25% drop',
    '  - Simple images have low token redundancy',
    '  - 4-bit quantization limits acceleration',
    '  - Drop ratio has diminishing returns',
]
ax3.text(0.05, 0.95, '\n'.join(image_info), transform=ax3.transAxes,
         fontsize=10, verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='#E3F2FD', alpha=0.8))
ax3.set_title('Synthetic Image QA Details')

# 右下：视频QA说明 + 实际回答样例
ax4 = axes[1, 1]
ax4.axis('off')
video_info = [
    'Real Video Frame QA',
    '',
    'Input : 5 frames from real video (1 fps)',
    'Questions: English (5 different questions)',
    '',
    'Sample answers (drop=0%):',
    '  Q: What is in this image?',
    '  A: "a foreign" (detected foreign text/screen)',
    '  Q: What is the person doing?',
    '  A: "screen" (detected screen content)',
    '',
    'Key findings:',
    '  - Speedup reaches 1.20x at 75% drop ratio',
    '  - Real video frames have higher redundancy',
    '  - Speedup improves as drop ratio increases',
    '  - Closer to paper result (1.30x) than image QA',
]
ax4.text(0.05, 0.95, '\n'.join(video_info), transform=ax4.transAxes,
         fontsize=10, verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='#FFF3E0', alpha=0.8))
ax4.set_title('Video Frame QA Details')

plt.tight_layout()
plt.savefig('v2drop_results_v2.png', dpi=150, bbox_inches='tight')
print('Saved: v2drop_results_v2.png')
plt.show()