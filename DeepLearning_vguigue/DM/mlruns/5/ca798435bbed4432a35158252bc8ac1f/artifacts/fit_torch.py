def fit_torch(model, x, y, x_val, y_val, EPOCH=60, lr=0.05, batch_size=128, patience=8, eps=1e-4,
              momentum=0.0, lr_decay=1.0, augment=False, freeze="aucun",
              amp=True, channels_last=True, snapshots=None, **_):    # ## Ajout claude ## amp, channels_last ; **_ ignore les hyperparamètres de construction du modèle (dropout, n_head ...), loggués par mlflow_load

    optimiseur = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimiseur, gamma=lr_decay)   # lr de l'epoch e = lr * lr_decay**e
    critere = nn.CrossEntropyLoss()
    perf_fit, min_loss, best_state, wait = [], float("inf"), None, 0

    # ## Ajout claude ## début : bf16 (autocast, sans GradScaler) et channels_last : uniquement sur GPU
    amp = amp and x.is_cuda
    if channels_last and x.is_cuda:
        model.to(memory_format=torch.channels_last)
    # ## Ajout claude ## fin

    barre_epoch = tqdm(range(EPOCH), desc="Epochs")
    for epoch in barre_epoch:
        model.train()

        if freeze == 'rn18':
            for module in model.modules():               # Faire en sorte que les moyennes mobiles ne bougent pas
                    if isinstance(module, nn.BatchNorm2d):
                        module.eval()

        somme_loss, correct = 0, 0
        perm = torch.randperm(len(x), device=x.device)                      # Remplace le DataLoader(...)
        for i in range(0, len(x) - len(x) % batch_size, batch_size):
            idx = perm[i:i + batch_size]
            xb, yb = x[idx], y[idx]

            if augment:
                xb = augmenter_torch(xb)
            # ## Ajout claude ## début : forward en bf16 ; loss et poids restent en float32
            if channels_last and xb.is_cuda:
                xb = xb.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                yhat = model(xb)
                loss = critere(yhat, yb)
            # ## Ajout claude ## fin
            optimiseur.zero_grad()
            loss.backward()
            optimiseur.step()

            somme_loss += loss.detach() * len(idx)          # remplace batch_loss.append(loss.item())
            correct += (yhat.argmax(dim=1) == yb).sum()     # remplace batch_accuracy.append((yhat.argmax(dim=1) == yb).float().mean().item())
        
        scheduler.step()    # fin d'epoch : mise à jour du lr

        batch_loss = [(somme_loss / len(x)).item()]
        batch_accuracy = [correct.item() / len(x)]
        val_loss, val_accuracy = evaluer_torch(model, x_val, y_val, batch_size)

        perf_fit.append([np.mean(batch_loss), np.mean(batch_accuracy), val_loss, val_accuracy])
        if mlflow.active_run():
            mlflow.log_metrics({"train_loss": round(float(np.mean(batch_loss)), 4), "train_acc": round(float(np.mean(batch_accuracy)), 4),
                                "val_loss": round(float(val_loss), 4), "val_acc": round(float(val_accuracy), 4)}, step=epoch)

        barre_epoch.set_postfix(loss=f"{np.mean(batch_loss):.4f}", val_loss=f"{val_loss:.4f}", val_acc=f"{val_accuracy:.4f}")

        if val_loss < min_loss - eps:
            wait, min_loss = 0, val_loss
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
        if snapshots is not None and (epoch + 1) in snapshots:       # ## Ajout ## état à la fin de cette epoch
            snapshots[epoch + 1] = copy.deepcopy(best_state)
        if wait >= patience:
            tqdm.write(f"Early stop at epoch {epoch + 1}")
            break

    model.load_state_dict(best_state)
    model.eval()
    print(f"Stop apres {len(perf_fit)} epochs : val_loss={min_loss:.4f}")
    return perf_fit
