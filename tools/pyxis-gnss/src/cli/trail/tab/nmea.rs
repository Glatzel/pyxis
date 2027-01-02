use std::collections::VecDeque;

use crossterm::event::KeyEvent;
use pyxis_nmea::common::{Identifier, Talker};
use ratatui::text::Line;
use ratatui::widgets::Paragraph;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TabNmea;

impl super::ITab for TabNmea {
    fn handle_key(&mut self, _key: KeyEvent) {}
    fn handle_mouse(&mut self, _mouse: crossterm::event::MouseEvent) {}
    fn draw(
        &mut self,
        f: &mut ratatui::Frame<'_>,
        area: ratatui::layout::Rect,
        raw_nmea: &VecDeque<(Talker, Identifier, String)>,
    ) -> mischief::Result<()> {
        let count = raw_nmea.len();

        let visible_lines = area.height as usize;

        let p = Paragraph::new(
            raw_nmea
                .iter()
                .skip(count.saturating_sub(visible_lines))
                .map(|f| Line::from(f.2.as_str()))
                .collect::<Vec<Line<'_>>>(),
        );

        f.render_widget(p, area);
        Ok(())
    }

    fn hint(&mut self) -> &'static [&'static str] { &["`b` Lock to Bottom", "`↑↓` Scroll"] }
}
