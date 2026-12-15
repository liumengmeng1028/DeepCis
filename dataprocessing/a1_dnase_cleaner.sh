#!/bin/bash
# 过滤Low-DNase和DNase-only数据


file="./resources/data/GM12878/cCRE/ENCFF428XFI_ENCFF280PUF_ENCFF469WVA_ENCFF644EEX.7group.bed"

temp_file="./resources/output/GM12878/GM12878_DNA.bed"


grep -v -e "Low-DNase" -e "DNase-only" "$file" > "$temp_file"

echo "GM12878过滤完成，统计完成"

awk '{
    count[$10]++
    total++
} END {
    for (type in count) print type, count[type]
    print "Total:", total
}' "$temp_file"


file="./resources/data/HepG2/cCRE/ENCFF546MZK_ENCFF732PJK_ENCFF795ONN_ENCFF357NFO.7group.bed"

temp_file="./resources/output/HepG2/HepG2_DNA.bed"


grep -v -e "Low-DNase" -e "DNase-only" "$file" > "$temp_file"

echo "HepG2过滤完成，统计完成"

awk '{
    count[$10]++
    total++
} END {
    for (type in count) print type, count[type]
    print "Total:", total
}' "$temp_file"


file="./resources/data/HMEC/cCRE/ENCFF009GAZ_ENCFF425YUM_ENCFF804LBC.7group.bed"

temp_file="./resources/output/HMEC/HMEC_DNA.bed"


grep -v -e "Low-DNase" -e "DNase-only" "$file" > "$temp_file"

echo "HMEC过滤完成，统计完成"

awk '{
    count[$10]++
    total++
} END {
    for (type in count) print type, count[type]
    print "Total:", total
}' "$temp_file"


file="./resources/data/IMR90/cCRE/ENCFF971HXR_ENCFF376ZIM_ENCFF699OAR_ENCFF105FHL.7group.bed"

temp_file="./resources/output/IMR90/IMR90_DNA.bed"


grep -v -e "Low-DNase" -e "DNase-only" "$file" > "$temp_file"

echo "IMR90过滤完成，统计完成"

awk '{
    count[$10]++
    total++
} END {
    for (type in count) print type, count[type]
    print "Total:", total
}' "$temp_file"


file="./resources/data/K562/cCRE/ENCFF414OGC_ENCFF806YEZ_ENCFF849TDM_ENCFF736UDR.7group.bed"

temp_file="./resources/output/K562/K562_DNA.bed"


grep -v -e "Low-DNase" -e "DNase-only" "$file" > "$temp_file"

echo "K562过滤完成，统计完成"

awk '{
    count[$10]++
    total++
} END {
    for (type in count) print type, count[type]
    print "Total:", total
}' "$temp_file"

file="./resources/data/Panc1/cCRE/ENCFF857RXA_ENCFF756NMQ_ENCFF493AZX_ENCFF004ITE.7group.bed"

temp_file="./resources/output/Panc1/Panc1_DNA.bed"


grep -v -e "Low-DNase" -e "DNase-only" "$file" > "$temp_file"

echo "Panc1过滤完成，统计完成"

awk '{
    count[$10]++
    total++
} END {
    for (type in count) print type, count[type]
    print "Total:", total
}' "$temp_file"
