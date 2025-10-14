class MavenEventTemplate:
    def __init__(self, tokens, events, input_style, output_style, vocab, lang):
        self.tokens = tokens
        self.events = events or []
        self.input_style = input_style
        self.output_style = output_style
        self.vocab = vocab
        self.lang = lang

    def get_training_data(self):
        results = []
        sentence = " ".join(self.tokens)

        for ev in self.events:
            trigger = ev.get("trigger", {})
            trigger_word = trigger.get("text", "")
            event_type = ev.get("type", "UNK")

            # trigger sample
            results.append((
                f"{sentence} <|triggerword|> {trigger_word} <|template|> {event_type}",
                f"<|triggerword|> {trigger_word} [{event_type}]",
                event_type,
                None,
                "trigger"
            ))

            # argument samples
            for arg in ev.get("arguments", []):
                role_type = arg.get("role", "UNK")
                arg_text = arg.get("text", "")
                results.append((
                    f"{sentence} <|triggerword|> {trigger_word} <|template|> {event_type}",
                    f"{arg_text} : {role_type}",
                    event_type,
                    None,
                    role_type
                ))

        return results


def event_template_generator(tokens, events, input_style, output_style, vocab, lang):
    return MavenEventTemplate(tokens, events, input_style, output_style, vocab, lang)
