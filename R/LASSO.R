df_complete<-read.csv("clinical.csv")
################LASSO
df<-df_complete[,-1]

##LASSO logistic regression (Outcome variable: electrical cardioversion)


library(glmnet)

set.seed(2026)

xdat <- df
xdat$`电复律` <- NULL

X <- model.matrix(~ . , data = xdat)
X <- X[, colnames(X) != "(Intercept)", drop = FALSE]


keep <- complete.cases(X) & !is.na(y)
X <- X[keep, , drop = FALSE]
y <- y[keep]


cvfit <- cv.glmnet(
  x = X, y = y,
  family = "binomial",
  alpha = 1,
  nfolds = 10,
  standardize = TRUE,
  type.measure = "deviance"
)

## Optimal lambda
lambda_min <- cvfit$lambda.min
lambda_1se <- cvfit$lambda.1se

lambda_min
lambda_1se

## 6) Extract variables included in the model (non-zero coefficients)
get_nonzero <- function(fit, s) {
  bmat <- as.matrix(coef(fit, s = s))   # (p+1) x 1
  vars <- rownames(bmat)
  coefs <- as.numeric(bmat[, 1])
  
  keep <- (coefs != 0) & (vars != "(Intercept)")
  
  if (!any(keep)) {
    return(data.frame(variable = character(0), coef = numeric(0)))
  }
  
  data.frame(
    variable = vars[keep],
    coef = coefs[keep],
    row.names = NULL
  )
}

sel_min <- get_nonzero(cvfit, "lambda.min")
sel_1se <- get_nonzero(cvfit, "lambda.1se")

sel_min
sel_1se





plot(cvfit)                       # CV误差-λ

tiff(file="E:\\AF\\运行结果\\LASSO_筛选变量_1.tiff", width=12, height=8, units="in", 
     compression="lzw", res=300)
plot(cvfit) 
dev.off()

plot(cvfit$glmnet.fit, xvar="lambda")  

if (nrow(sel_min) > 0) {
  X_sel <- X[, sel_min$variable, drop = FALSE]
  fit_glm <- glm(y ~ ., data = as.data.frame(X_sel), family = binomial())
  summary(fit_glm)
}


####Selected variables
sel_min$variable







