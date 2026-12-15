# 进行correct校正hic

#hic_cool_H1_raw="./resources/output/H1/H1_10kb.cool"
#ICE_H1_1="./resources/output/H1/corrected_raw_matrix_1.cool"
#diagnostic_plot_1="./resources/output/H1/diagnostic_plot_1.png"
#
#
## 经过ICE校正
#echo "ICE correction for H1..."
## 宽松校正（1）
#hicCorrectMatrix correct --matrix "$hic_cool_H1_raw" --correctionMethod ICE --filterThreshold -1.5 5 --outFileName "$ICE_H1_1" || { echo "ICE correction 1 failed for H1"; exit 1; }
#echo "diagnostic plotting for H1..."
## 绘制诊断图
#hicCorrectMatrix diagnostic_plot -m "$ICE_H1_1" -o "$diagnostic_plot_1" || { echo "Diagnostic plot 1 failed for H1"; exit 1; }
#
#echo "H1 ICE correction and diagnostic plotting completed successfully!"

#hic_cool_HCT116_raw="./resources/output/HCT116/HCT116_10kb.cool"
#ICE_HCT116_1="./resources/output/HCT116/corrected_raw_matrix_1.cool"
#diagnostic_plot_1="./resources/output/HCT116/diagnostic_plot_1.png"
#
## 经过ICE校正
#echo "ICE correction for HCT116..."
#hicCorrectMatrix correct --matrix "$hic_cool_HCT116_raw" --correctionMethod ICE --filterThreshold -1 5 --outFileName "$ICE_HCT116_1" || { echo "ICE correction failed for HCT116"; exit 1; }
# 绘制诊断图
#echo "diagnostic plotting for HCT116..."
#hicCorrectMatrix diagnostic_plot -m "$ICE_HCT116_1" -o "$diagnostic_plot_1" || { echo "Diagnostic plot failed for HCT116"; exit 1; }
#
#echo "HCT116 ICE correction and diagnostic plotting completed successfully!"
#
#hic_cool_HeLaS3_raw="./resources/output/HeLa-S3/HeLaS3_10kb.cool"
#ICE_HeLaS3_1="./resources/output/HeLa-S3/corrected_raw_matrix_1.cool"
#diagnostic_plot_1="./resources/output/HeLa-S3/diagnostic_plot_1.png"
#
## 经过ICE校正
#echo "ICE correction for HeLa-S3..."
#hicCorrectMatrix correct --matrix "$hic_cool_HeLaS3_raw" --correctionMethod ICE --filterThreshold -1.5 5 --outFileName "$ICE_HeLaS3_1" || { echo "ICE correction failed for HeLa-S3"; exit 1; }
# 绘制诊断图
#echo "diagnostic plotting for HeLa-S3..."
#hicCorrectMatrix diagnostic_plot -m "$ICE_HeLaS3_1" -o "$diagnostic_plot_1" || { echo "Diagnostic plot failed for HeLa-S3"; exit 1; }
#
#echo "HeLa-S3 ICE correction and diagnostic plotting completed successfully!"

#hic_cool_Panc1_raw="./resources/output/Panc1/Panc1_10kb.cool"
#ICE_Panc1_1="./resources/output/Panc1/corrected_raw_matrix_1.cool"
#diagnostic_plot_1="./resources/output/Panc1/diagnostic_plot_1.png"
#
## 经过ICE校正
#echo "ICE correction for Panc1..."
#hicCorrectMatrix correct --matrix "$hic_cool_Panc1_raw" --correctionMethod ICE --filterThreshold -1 5 --outFileName "$ICE_Panc1_1" || { echo "ICE correction failed for Panc1"; exit 1; }
# 绘制诊断图
#echo "diagnostic plotting for Panc1..."
#hicCorrectMatrix diagnostic_plot -m "$ICE_Panc1_1" -o "$diagnostic_plot_1" || { echo "Diagnostic plot failed for Panc1"; exit 1; }
#
#echo "Panc1 ICE correction and diagnostic plotting completed successfully!"

hic_cool_IMR90_raw="./resources/output/IMR90/IMR90_10kb.cool"
ICE_IMR90_1="./resources/output/IMR90/corrected_raw_matrix_1.cool"
diagnostic_plot_1="./resources/output/IMR90/diagnostic_plot_1.png"

# 经过ICE校正
echo "ICE correction for IMR90..."
hicCorrectMatrix correct --matrix "$hic_cool_IMR90_raw" --correctionMethod ICE --filterThreshold -1 5 --outFileName "$ICE_IMR90_1" || { echo "ICE correction 1 failed for IMR90"; exit 1; }

# 绘制诊断图
echo "diagnostic plotting for IMR90..."
hicCorrectMatrix diagnostic_plot -m "$ICE_IMR90_1" -o "$diagnostic_plot_1" || { echo "Diagnostic plot 1 failed for IMR90"; exit 1; }

echo "IMR90 ICE correction and diagnostic plotting completed successfully!"

hic_cool_GM12878_raw="./resources/output/GM12878/GM12878_10kb.cool"
ICE_GM12878_1="./resources/output/GM12878/corrected_raw_matrix_1.cool"
diagnostic_plot_1="./resources/output/GM12878/diagnostic_plot_1.png"


## 经过ICE校正
#echo "ICE correction for GM12878..."
## 宽松校正（1）
#hicCorrectMatrix correct --matrix "$hic_cool_GM12878_raw" --correctionMethod ICE --filterThreshold -1 5 --outFileName "$ICE_GM12878_1" || { echo "ICE correction 1 failed for GM12878"; exit 1; }
#echo "diagnostic plotting for GM12878..."
## 绘制诊断图
#hicCorrectMatrix diagnostic_plot -m "$ICE_GM12878_1" -o "$diagnostic_plot_1" || { echo "Diagnostic plot 1 failed for GM12878"; exit 1; }
#
#echo "GM12878 ICE correction and diagnostic plotting completed successfully!"
#
#hic_cool_K562_raw="./resources/output/K562/K562_10kb.cool"
#ICE_K562_1="./resources/output/K562/corrected_raw_matrix_1.cool"
#diagnostic_plot_1="./resources/output/K562/diagnostic_plot_1.png"
#
## 经过ICE校正
#echo "ICE correction for K562..."
#hicCorrectMatrix correct --matrix "$hic_cool_K562_raw" --correctionMethod ICE --filterThreshold -1 5 --outFileName "$ICE_K562_1" || { echo "ICE correction 1 failed for K562"; exit 1; }
## 绘制诊断图
#echo "diagnostic plotting for K562..."
#hicCorrectMatrix diagnostic_plot -m "$ICE_K562_1" -o "$diagnostic_plot_K562_1" || { echo "Diagnostic plot 1 failed for K562"; exit 1; }
#
#echo "K562 ICE correction and diagnostic plotting completed successfully!"
#
#hic_cool_HepG2_raw="./resources/output/HepG2/HepG2_10kb.cool"
#ICE_HepG2_1="./resources/output/HepG2/corrected_raw_matrix_1.cool"
#diagnostic_plot_1="./resources/output/HepG2/diagnostic_plot_1.png"
#
## 经过ICE校正
#echo "ICE correction for HepG2..."
#hicCorrectMatrix correct --matrix "$hic_cool_HepG2_raw" --correctionMethod ICE --filterThreshold -2 5 --outFileName "$ICE_HepG2_1" || { echo "ICE correction failed for HepG2"; exit 1; }
# 绘制诊断图
#echo "diagnostic plotting for HepG2..."
#hicCorrectMatrix diagnostic_plot -m "$ICE_HepG2_1" -o "$diagnostic_plot_1" || { echo "Diagnostic plot failed for HepG2"; exit 1; }
#
#echo "HepG2 ICE correction and diagnostic plotting completed successfully!"
#
