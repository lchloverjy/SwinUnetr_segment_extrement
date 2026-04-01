if (!require("BiocManager", quietly = TRUE))
  install.packages("BiocManager")

BiocManager::install("sva")
install.packages("tidyverse")
install.packages("ggfortify") 
# ==============================================================================
#  Load Packages and Read Data
# ==============================================================================
library(sva)
library(tidyverse)

# Read data (assuming the data is in wide format: each row is a patient, each column is a feature)
#Please make sure your CSV includes：PatientID, Batch, Outcome, AF_type, Age... 以及 radiomics_1, radiomics_2...
df <- read.xlsx("所有医院的影像临床特征_1.xlsx")

convert_types_clinical <- function(df) {

  

  binary_vars <- c("电复律", "hypertension", "AF-type","Batch")
  binary_vars <- intersect(binary_vars, names(df))
  
  df[binary_vars] <- lapply(df[binary_vars], as.factor)
  

  other_vars <- setdiff(names(df), c( binary_vars))
  
  df[other_vars] <- lapply(df[other_vars], as.numeric)
  
  return(df)
}
df$`住院号`<-as.numeric(df$`住院号`)
df <- convert_types_clinical(df)

table(df$Batch)



radiomics_cols <- colnames(df)[2:643] 
dat_matrix <- t(as.matrix(df[, radiomics_cols]))

mod = model.matrix(~ as.factor(`电复律`) , data=df)

batch <- df$Batch

# ==============================================================================
#  Execute Reference-batch ComBat
df$Batch<-as.factor(df$Batch)
dim(dat_matrix) 

library(BiocParallel)


serial_param <- SerialParam()



combat_edata <- ComBat(dat = dat_matrix, 
                       batch = batch, 
                       mod = mod, 
                       par.prior = TRUE, 
                       ref.batch = "1",
                       BPPARAM = serial_param) 

df_harmonized_1 <- as.data.frame(t(combat_edata))
write.csv(df_harmonized_1,"harmonized_1.csv")


# ==============================================================================
library(ggplot2)
library(ggfortify)
library(gridExtra)

data_before <- df[, radiomics_cols]
other_vars <- setdiff(names(data_before), c("住院号", "电复律"))

data_before[other_vars] <- lapply(data_before[other_vars], as.numeric)
pca_before <- prcomp(data_before_clean, scale. = TRUE)


plot_meta <- data.frame(
  Batch = as.factor(df$Batch),
  Cardioversion = as.factor(df$`电复律`)
)

p1 <- autoplot(pca_before, data = plot_meta, 
               colour = 'Batch', 
               frame = TRUE, 
               frame.type = 'norm',
               alpha = 0.6) +
  ggtitle("A. Before ComBat") +
  theme_bw() + 
  theme(plot.title = element_text(hjust = 0.5, face="bold"), legend.position = "bottom")

# --- 图 B: After ComBat ---

pca_after <- prcomp(df_harmonized_1, scale. = TRUE)

p2 <- autoplot(pca_after, data = plot_meta, 
               colour = 'Batch', 
               frame = TRUE, 
               frame.type = 'norm',
               alpha = 0.6) +
  ggtitle("B. After ComBat") +
  theme_bw() +
  theme(plot.title = element_text(hjust = 0.5, face="bold"), legend.position = "bottom")


tiff(file="C:\\Users\\HP\\Desktop\\结果\\combat分析.tiff", width=8, height=6, units="in", 
     compression="lzw", res=300)
grid.arrange(p1, p2, ncol = 2)
dev.off()



