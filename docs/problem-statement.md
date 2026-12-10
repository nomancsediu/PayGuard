# Problem Statement

Mobile payment fraud can drain a customer account through a TRANSFER
transaction followed by a CASH_OUT. A detection system must flag the
transaction **before** the money leaves, using only information
available at transaction time.

This project uses the PaySim synthetic transaction log
(6,362,620 transactions, 8,213 fraud = 0.1291%) and answers three
questions:

1. **Can fraud be detected from transaction-time information alone?**
   Features are limited to step/time, type, amount, sender and receiver
   balances, and balance changes. No post-transaction flag is used.
2. **Which signals actually matter?**
   Single features are weak (the strongest correlation with fraud is
   only 0.077 for amount), so the model must combine several weak
   signals: transaction type, amount, account balances and balance
   changes.
3. **What is it worth in money terms?**
   Under the business model used here — the company receives 25% of
   each correctly caught fraud amount, 5% of each false-alarm amount,
   and returns 100% of each missed fraud amount — a good detector is
   profitable only if it catches large fraud amounts while keeping
   false alarms low.

Key difficulties: extreme class imbalance (fraud is 0.1291% of rows),
fraud occurring only in TRANSFER and CASH_OUT, and fraud concentration
changing over time, which is why the data is split by step instead of
randomly.

PayGuard's goal is a simple two-tab app: check one transaction or
upload a CSV, and get a risk score with plain-language reasons.
