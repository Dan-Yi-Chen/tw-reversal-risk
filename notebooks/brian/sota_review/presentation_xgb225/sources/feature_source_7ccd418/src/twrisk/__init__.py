"""分析層 —— 三個人共用的特徵與模型。

與 `twdata`(資料層)分開:
    twdata  負責「資料對不對」(抓取、清洗、稽核)—— 已完成
    twrisk  負責「怎麼用資料」(特徵、標籤、模型)—— 你們的專題主體

🔴 這裡是**共用區**。改這裡的程式要走分支 + Pull Request,請另一位組員看過再合併
   (流程見 CONTRIBUTING.md)。個人的探索請放 `notebooks/你的名字/`,那裡可以直接推。

    from twrisk.features import ...
    from twrisk.models import ...
"""
